"""
tui.py - GeneWeaver terminal dashboard (Week 2 scaffold, built with Textual).

Shows, live while a scan runs:
    * progress bar over genomic bases processed (the chunking progress)
    * status panel: backend, chunk number, speed, elapsed time, hits so far, GPU memory (if pynvml)
    * a table of hits as they are found
    * a log of events

The scan runs in a background thread (a Textual "thread worker") so the interface never freezes.
Week 3 adds scores to the table, Week 4 adds the red mismatch viewer and live GPU utilization.

Usage:
  python tui.py --fasta data/chr21.fa --guide GACGCATAAAGATGAGACGC --max-mm 3
  python tui.py --fasta data/chr21.fa --guide ... --backend numpy        # no GPU needed
  python tui.py --fasta ... --guide ... --start 20000000 --end 25000000     # scan a slice
Keys:  q = quit
Run it in a real terminal (VS Code terminal or your OS terminal), not inside a notebook cell.
"""
import argparse
import time

from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Footer, Header, ProgressBar, RichLog, Static

from parser import GUIDE_LEN, chunk_genome

MAX_TABLE_ROWS = 2000


def fasta_lengths(path: str) -> dict:
    """{record id: length} by reading lines only (fast, no Biopython)."""
    out, cur = {}, None
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b">"):
                cur = line[1:].split()[0].decode()
                out[cur] = 0
            elif cur is not None:
                out[cur] += len(line.strip())
    return out


def pick_backend(name: str, guide: str, max_mm: int, chunk_size: int):
    """Return (label, search_one_chunk(chunk) -> hits). 'auto' tries GPU, then NumPy."""
    if name in ("auto", "gpu"):
        try:
            import gpu_search
            if gpu_search.gpu_available():
                s = gpu_search.GPUSearcher(guide, max_mm, max_chunk_bases=chunk_size)
                s.warm_up()
                return "GPU (Numba CUDA)", s.search_chunk
            if name == "gpu":
                raise RuntimeError("no CUDA GPU available")
        except ImportError:
            if name == "gpu":
                raise
    if name in ("auto", "numpy"):
        import numpy as np
        import numpy_search
        from parser import encode, reverse_complement
        g = encode(guide)
        g_rc = reverse_complement(g)
        return "CPU (NumPy)", lambda ch: numpy_search.search_chunk(ch, g, g_rc, max_mm)
    import cpu_baseline
    from parser import encode, reverse_complement
    g = encode(guide)
    gb, grb = g.tobytes(), reverse_complement(g).tobytes()
    return "CPU (pure Python)", lambda ch: cpu_baseline.search_chunk(ch, gb, grb, max_mm)


def gpu_memory_text() -> str:
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        m = pynvml.nvmlDeviceGetMemoryInfo(h)
        return f"{m.used / 1e9:.2f} / {m.total / 1e9:.2f} GB"
    except Exception:
        return "n/a"


class GeneWeaverApp(App):
    TITLE = "GeneWeaver"
    SUB_TITLE = "GPU-accelerated CRISPR off-target search"
    BINDINGS = [("q", "quit", "Quit")]
    CSS = """
    #left   { width: 42; padding: 0 1; }
    #status { height: auto; border: round $primary; padding: 0 1; }
    #bar    { margin: 1 0; }
    #table  { height: 1fr; border: round $primary; }
    #log    { height: 10; border: round $primary; }
    """

    def __init__(self, fasta, guide, max_mm, chunk_size, backend, region):
        super().__init__()
        self.fasta, self.guide, self.max_mm = fasta, guide.upper(), max_mm
        self.chunk_size, self.backend_name, self.region = chunk_size, backend, region
        self._stop = False
        self.finished = False
        self.total_hits = 0
        self.error = None

    # ------------------------------------------------------------------ layout
    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            with Vertical(id="left"):
                yield Static("starting...", id="status")
                yield ProgressBar(total=100, id="bar", show_eta=True)
                yield RichLog(id="log", wrap=True, markup=True)
            yield DataTable(id="table")
        yield Footer()

    def on_mount(self) -> None:
        t = self.query_one("#table", DataTable)
        t.add_columns("Chromosome", "Position", "Strand", "Mismatches")
        t.cursor_type = "row"
        self.query_one("#log", RichLog).write(
            f"Guide [b]{self.guide}[/b], max mismatches {self.max_mm}")
        self.run_scan()

    def on_unmount(self) -> None:
        self._stop = True

    # ------------------------------------------------------------------ UI updates (main thread)
    def ui_status(self, text: str) -> None:
        self.query_one("#status", Static).update(text)

    def ui_progress(self, done: int) -> None:
        self.query_one("#bar", ProgressBar).update(progress=done)

    def ui_total(self, total: int) -> None:
        self.query_one("#bar", ProgressBar).update(total=max(1, total), progress=0)

    def ui_log(self, text: str) -> None:
        self.query_one("#log", RichLog).write(text)

    def ui_hits(self, hits) -> None:
        t = self.query_one("#table", DataTable)
        for chrom, pos, strand, mm in hits:
            if t.row_count >= MAX_TABLE_ROWS:
                break
            t.add_row(chrom, f"{pos:,}", strand, str(mm))

    # ------------------------------------------------------------------ the scan (worker thread)
    @work(thread=True, exclusive=True)
    def run_scan(self) -> None:
        ui = self.call_from_thread
        try:
            lengths = fasta_lengths(self.fasta)
            if self.region:
                lo, hi = self.region
                total = sum(max(0, min(L, hi if hi else L) - lo) for L in lengths.values())
                offsets = {k: 0 for k in lengths}
            else:
                lo = 0
                total = sum(lengths.values())
                offsets, acc = {}, 0
                for k, L in lengths.items():
                    offsets[k] = acc
                    acc += L
            ui(self.ui_total, total)
            ui(self.ui_log, f"{len(lengths)} sequence(s), {total:,} bases to scan")

            label, search = pick_backend(self.backend_name, self.guide, self.max_mm, self.chunk_size)
            ui(self.ui_log, f"Backend: [b]{label}[/b]")

            t0 = time.perf_counter()
            n_chunks = 0
            done = 0
            for ch in chunk_genome(self.fasta, self.chunk_size, region=self.region):
                if self._stop:
                    return
                hits = search(ch)
                n_chunks += 1
                self.total_hits += len(hits)
                done = offsets[ch.chrom] + (ch.start - lo) + ch.n_owned
                el = time.perf_counter() - t0
                rate = done / el if el > 0 else 0
                ui(self.ui_progress, done)
                if hits:
                    ui(self.ui_hits, hits)
                ui(self.ui_status,
                   f"[b]Backend[/b]  {label}\n"
                   f"[b]Chunk[/b]    {n_chunks}  ({ch.chrom})\n"
                   f"[b]Position[/b] {ch.start + ch.n_owned:,}\n"
                   f"[b]Speed[/b]    {rate / 1e6:,.1f} M bases/s\n"
                   f"[b]Elapsed[/b]  {el:,.1f} s\n"
                   f"[b]Hits[/b]     {self.total_hits:,}\n"
                   f"[b]GPU mem[/b]  {gpu_memory_text()}")
            ui(self.ui_progress, total)
            self.finished = True
            ui(self.ui_log, f"[green]Done.[/green] {self.total_hits:,} hits in "
                            f"{time.perf_counter() - t0:,.1f} s over {n_chunks} chunks.")
        except Exception as e:          # show the error in the UI instead of dying silently
            self.error = e
            ui(self.ui_log, f"[red]Error: {type(e).__name__}: {e}[/red]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--guide", required=True)
    ap.add_argument("--max-mm", type=int, default=3)
    ap.add_argument("--chunk-size", type=int, default=5_000_000)
    ap.add_argument("--backend", choices=["auto", "gpu", "numpy", "python"], default="auto")
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--end", type=int, default=None)
    a = ap.parse_args()
    if len(a.guide) != GUIDE_LEN:
        ap.error(f"guide must be {GUIDE_LEN} letters")
    region = (a.start or 0, a.end) if (a.start is not None or a.end is not None) else None
    GeneWeaverApp(a.fasta, a.guide, a.max_mm, a.chunk_size, a.backend, region).run()


if __name__ == "__main__":
    main()

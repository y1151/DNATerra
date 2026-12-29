"""Render a DNATerra report that opens directly from a local HTML file."""

from base64 import b64encode
from html import escape
from pathlib import Path, PurePosixPath
from urllib.parse import quote


STYLE = Path(__file__).with_name("style.css")
SUMMARY_FILENAME = "summary_table_sample.txt"


def _artifact_path(root: Path, relative: str) -> Path:
    name = PurePosixPath(relative)
    if name.is_absolute() or ".." in name.parts or "\\" in relative:
        raise ValueError(f"Invalid report artifact path: {relative}")
    path = root.joinpath(*name.parts).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Invalid report artifact path: {relative}")
    return path


def _data_url(path: Path, media_type: str) -> str:
    payload = b64encode(path.read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{payload}"


def _render_figure(root: Path, item: dict) -> str:
    path = _artifact_path(root, item["path"])
    if path.suffix.lower() != ".svg":
        raise ValueError(f"Expected an SVG report figure: {path}")
    label = escape(item["label"])
    uri = _data_url(path, "image/svg+xml")
    return (
        f'<figure><figcaption><a href="{uri}" download="{escape(path.name)}">'
        f'{label}</a></figcaption><img src="{uri}" alt="{label}"></figure>'
    )


def _render_download(root: Path, item: dict) -> str:
    relative = item["path"]
    path = _artifact_path(root, relative)
    label = escape(item["label"])
    if path.name == SUMMARY_FILENAME:
        uri = _data_url(path, "text/tab-separated-values;charset=utf-8")
        download = path.with_suffix(".tsv").name
    else:
        uri = quote(relative, safe="/")
        download = path.name
    return f'<li><a href="{escape(uri)}" download="{escape(download)}">{label}</a></li>'


def write_report_html(root: Path, report: dict, input_label: str) -> Path:
    """Embed the summary and figures and link to detailed tables in the run."""
    root = root.resolve(strict=True)
    style = STYLE.read_text(encoding="utf-8")
    summary = "\n".join(
        f'<tr><th scope="row">{escape(row["label"])}</th>'
        f'<td>{escape("NA" if row["value"] is None else str(row["value"]))}</td></tr>'
        for row in report["summary"]
    )
    notes = "\n".join(f"<li>{escape(note)}</li>" for note in report.get("notes", []))
    notes_markup = f'<ul id="notes">{notes}</ul>' if notes else ""
    figures = "\n".join(_render_figure(root, item) for item in report["figures"])
    links = "\n".join(_render_download(root, item) for item in report["downloads"])
    downloads_note = (
        '<p class="hint">Keep the <code>sample/tables/</code> folder beside this HTML '
        'to open the detailed tables.</p>'
        if any(PurePosixPath(item["path"]).name != SUMMARY_FILENAME for item in report["downloads"])
        else ""
    )
    output = root / "report.html"
    staging = output.with_suffix(".html.tmp")
    staging.write_text(
        f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
  <title>DNATerra | Noise analysis</title>
  <style>{style}</style>
</head>
<body>
  <header><div class="shell"><h1><span>DNATerra</span> noise analysis</h1></div></header>
  <main class="shell">
    <section aria-labelledby="summary-title">
      <h2 id="summary-title">Summary</h2>
      <p class="hint">{escape(input_label)}</p>
      <table aria-label="Noise statistics"><tbody>{summary}</tbody></table>
      {notes_markup}
    </section>
    <section aria-label="Noise figures"><div id="figures">{figures}</div></section>
    <section aria-labelledby="downloads-title">
      <h2 id="downloads-title">Downloads</h2>
      <ul id="downloads">{links}</ul>
      {downloads_note}
    </section>
  </main>
</body>
</html>
''',
        encoding="utf-8",
    )
    staging.replace(output)
    return output

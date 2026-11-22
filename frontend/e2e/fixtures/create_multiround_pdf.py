"""Generate a tiny, deterministic synthetic PDF used only in isolated E2E tests."""

from pathlib import Path

from reportlab.pdfgen.canvas import Canvas

path = Path(__file__).with_name("multiround-pages.pdf")
if path.exists():
    raise SystemExit("Fixture already exists; refusing to overwrite it.")
canvas = Canvas(str(path), pagesize=(400, 400), invariant=1)
canvas.setTitle("Multiround GPU Fixture")
canvas.drawString(20, 370, "RiverModel uses Lumen.")
canvas.setFillColorRGB(0.8, 0.2, 0.1)
canvas.rect(45, 110, 200, 160, fill=1, stroke=0)
canvas.showPage()
canvas.setFillColorRGB(0, 0, 0)
canvas.drawString(20, 370, "Lumen is evaluated on GraniteBench.")
canvas.setFillColorRGB(0.1, 0.3, 0.8)
canvas.rect(45, 110, 200, 160, fill=1, stroke=0)
canvas.showPage()
canvas.save()

from pathlib import Path
import textwrap

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


OUTPUT = Path(__file__).resolve().parents[1] / "samples"
OUTPUT.mkdir(exist_ok=True)


def invoice_text(
    vendor,
    tax_id,
    number,
    date,
    po,
    subtotal,
    total,
    description,
    qty,
    unit_price,
    terms="Net 30",
):
    return "\n".join(
        [
            "INVOICE",
            f"Vendor: {vendor}",
            f"Vendor Tax ID: {tax_id}",
            f"Invoice Number: {number}",
            f"Invoice Date: {date}",
            f"PO Number: {po}" if po else "",
            f"Subtotal: ${subtotal:.2f}",
            "Tax: $0.00",
            "Tax Rate: 0%",
            f"Total Amount: ${total:.2f}",
            f"Payment Terms: {terms}",
            f"Line Item: {description} | Qty: {qty} | Unit Price: ${unit_price:.2f}",
        ]
    )


def save_text_pdf(path, content):
    pdf = canvas.Canvas(str(path), pagesize=letter)
    pdf.setFont("Helvetica", 11)
    y = 740
    for line in content.splitlines():
        if line:
            pdf.drawString(55, y, line)
        y -= 24
    pdf.save()


samples = {
    "clean_match.pdf": invoice_text(
        "Apex Cloud Logistics", "12-3456789", "SAMPLE-CLEAN-01", "2026-12-01",
        "PO-2026-101", 4500, 4500, "Enterprise Freight Routing License", 10, 450,
    ),
    "split_delivery_part_1.pdf": invoice_text(
        "Vanguard Packaging Co", "98-7654321", "SAMPLE-SPLIT-01A", "2026-12-02",
        "PO-2026-102", 2500, 2500, "Corrugated Thermal Containers", 100, 25,
    ),
    "split_delivery_overbilled.pdf": invoice_text(
        "Vanguard Packaging Co", "98-7654321", "SAMPLE-SPLIT-01B", "2026-12-03",
        "PO-2026-102", 2500, 2500, "Corrugated Thermal Containers", 100, 25,
    ),
    "price_increase_review.pdf": invoice_text(
        "Meridian Security Systems", "22-3334444", "SAMPLE-PRICE-01", "2026-12-04",
        "PO-2026-103", 6375, 6375, "Biometric Dock Scanners", 4, 1593.75,
    ),
    "renumbered_duplicate.pdf": invoice_text(
        "Apex Cloud Logistics", "12-3456789", "SAMPLE-CLEAN-02", "2026-12-01",
        "PO-2026-101", 4500, 4500, "Enterprise Freight Routing License", 10, 450,
    ),
}

for filename, content in samples.items():
    save_text_pdf(OUTPUT / filename, content)

scan_text = invoice_text(
    "Northstar Office Supply", "33-4445555", "SAMPLE-SCAN-01", "2026-12-05",
    "", 1700, 1700, "Thermal Label Rolls", 200, 8.5,
)
image = Image.new("RGB", (1275, 1650), "white")
draw = ImageDraw.Draw(image)
font = ImageFont.load_default(size=30)
y = 100
for paragraph in scan_text.splitlines():
    for line in textwrap.wrap(paragraph, width=55) or [""]:
        draw.text((100, y), line, fill="black", font=font)
        y += 52
image_path = OUTPUT / "scan_no_po.png"
image.save(image_path)
pdf = canvas.Canvas(str(OUTPUT / "image_only_scan_no_po.pdf"), pagesize=letter)
pdf.drawImage(str(image_path), 30, 30, width=552, height=732, preserveAspectRatio=True)
pdf.save()
image_path.unlink()

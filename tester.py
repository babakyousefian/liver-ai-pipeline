from GUI_update import PDFExporter, THEMES, HAS_REPORTLAB

if not HAS_REPORTLAB:
    print("❌ reportlab not installed")
    exit(1)

exporter = PDFExporter(
    theme=THEMES["theme_dark_aqua"],
    lang="English",
)

ok = exporter.generate(
    output_path="test_report.pdf",
    username="babak",
    image_path="path/to/some/image.png",  # ← مسیر تصویر تست
    grid=2,
    confidence=0.953,
    all_probs={0: 0.021, 1: 0.015, 2: 0.953, 3: 0.011},
    model_name="ResNet50 KD Student",
    model_version="v3.0",
)

print(f"Result: {ok}")
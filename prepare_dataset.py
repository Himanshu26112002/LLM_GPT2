import PyPDF2

pdf_file = "mb.pdf"

with open(pdf_file, "rb") as f:
    reader = PyPDF2.PdfReader(f)
    mb_text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            mb_text += page_text + "\n"

# clean text
mb_text = "\n".join([line.strip() for line in mb_text.splitlines() if line.strip()])

# save as UTF-8
with open("mahabharata_hindi.txt", "w", encoding="utf-8") as out_file:
    out_file.write(mb_text)

print(f"Mahabharata text extracted ✅ {len(mb_text)} characters saved to 'mahabharata_hindi.txt'")


import PyPDF2

def pdf_to_txt(pdf_path, txt_path):
    try:
        with open(pdf_path, 'rb') as pdf_file:
            pdf_reader = PyPDF2.PdfReader(pdf_file)      
            num_pages = len(pdf_reader.pages)
            print(f"Processing {num_pages} pages...")
            
            text = ""
            for page_num in range(num_pages):
                page = pdf_reader.pages[page_num]
                text += page.extract_text()
                text += f"\n\n--- Page {page_num + 1} ---\n\n"
            
            with open(txt_path, 'w', encoding='utf-8') as txt_file:
                txt_file.write(text)
            
            print(f"Successfully extracted text to {txt_path}")
            
    except FileNotFoundError:
        print(f"Error: The file {pdf_path} was not found.")
    except Exception as e:
        print(f"An error occurred: {str(e)}")
        
pdf_to_txt("highRelevenceDocs.pdf", "highRelevence.txt")
pdf_to_txt("lowRelevenceDocs.pdf", "lowRelevenvce.txt")

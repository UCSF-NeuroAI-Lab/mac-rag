#%%
import os
from PyPDF2 import PdfReader

#%%
# Folder containing papers as PDFs
pdf_folder = '/data/mac_copilot_mac_knowledge/pdf_versions'
# store the text files
output_folder = '/data/mac_copilot_mac_knowledge/text_only_versions'

# Create the new folder for text files if it doesn't exist
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Loop through all PDF files in the folder
for filename in os.listdir(pdf_folder):
    print("Converting " + filename + " to .txt")
    if filename.endswith('.pdf'):
        pdf_path = os.path.join(pdf_folder, filename)
        text_output_path = os.path.join(output_folder, filename.replace('.pdf', '.txt'))

        # Check if the text file already exists
        if os.path.exists(text_output_path):
            print(f'{text_output_path} already exists. Skipping...')
            continue

        # Open the PDF and extract text
        with open(pdf_path, 'rb') as pdf_file:
            try:
                reader = PdfReader(pdf_file)
            except:
                print(filename + "is corrupted")
                continue
            extracted_text = ''

            for page in reader.pages:
                extracted_text += page.extract_text()

            # Write the extracted text to a new text file in the output folder
            with open(text_output_path, 'w', encoding='utf-8') as text_file:
                text_file.write(extracted_text)

        print(f'Text extracted from {filename} and saved to {text_output_path}')

# %%

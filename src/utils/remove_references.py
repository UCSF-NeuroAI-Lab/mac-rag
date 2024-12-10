import os

def remove_after_references(folder_path):
    """
    Parse all text files in the given folder and remove everything after the word 'References:'.
    """
    for file_name in os.listdir(folder_path):
        if file_name.endswith(".txt"):
            file_path = os.path.join(folder_path, file_name)
            try:
                with open(file_path, "r", encoding="utf-8") as file:
                    content = file.read()
                
                # Find the position of "References:" and truncate
                split_point = content.find("References")
                if split_point != -1:
                    content = content[:split_point].strip()
                else:
                    print("no References")
                
                # Overwrite the file with the modified content
                with open(file_path, "w", encoding="utf-8") as file:
                    file.write(content)
                
                print(f"Processed: {file_name}")
            except Exception as e:
                print(f"Error processing {file_name}: {e}")

# Specify the folder containing the text files
folder_path = "/data/mac_copilot_mac_knowledge/text_only_versions"

# Call the function
remove_after_references(folder_path)
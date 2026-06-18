import nbformat

with open('detection.ipynb', 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

# The clean_text definition should go right before the cell that does X_train, X_test = train_test_split(...)
clean_text_cell_code = """def clean_text(text):
    import re
    import string
    text = str(text).lower()
    text = re.sub(f"[{string.punctuation}]", " ", text)
    text = re.sub(r"\\d+", " ", text)
    tokens = text.split()
    if USE_NLTK:
        tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in STOPWORDS]
    else:
        tokens = [word for word in tokens if word not in STOPWORDS]
    return " ".join(tokens)

df["clean_text"] = df["text"].apply(clean_text)
"""

clean_text_cell = nbformat.v4.new_code_cell(clean_text_cell_code)

# Find the index of the train_test_split cell
insert_idx = -1
for i, cell in enumerate(nb.cells):
    if cell.cell_type == 'code' and 'train_test_split' in cell.source and 'df["clean_text"]' in cell.source:
        insert_idx = i
        break

if insert_idx != -1:
    nb.cells.insert(insert_idx, clean_text_cell)
    with open('detection.ipynb', 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)
    print("Notebook fixed.")
else:
    print("Could not find where to insert the cell.")

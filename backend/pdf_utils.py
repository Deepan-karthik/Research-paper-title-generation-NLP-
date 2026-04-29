# ─────────────────────────────────────────────────────────────
# pdf_utils.py
# Extracts abstract from uploaded research paper PDF
# ─────────────────────────────────────────────────────────────
import fitz   # PyMuPDF
import re


def extract_text_from_pdf(pdf_file):
    """
    Extract full text from a PDF file.
    pdf_file: file path string OR file-like object (from Streamlit uploader)
    Returns : full text string or None on failure
    """
    try:
        if isinstance(pdf_file, str):
            doc = fitz.open(pdf_file)
        else:
            # Streamlit uploads as BytesIO — read bytes first
            pdf_bytes = pdf_file.read()
            doc = fitz.open(stream=pdf_bytes, filetype='pdf')

        full_text = ''
        for page in doc:
            full_text += page.get_text()
        doc.close()
        return full_text

    except Exception as e:
        print(f'PDF extraction error: {e}')
        return None


def extract_abstract(full_text):
    """
    Extract the abstract section from full paper text.
    Returns: abstract string or None if not found
    """
    if not full_text:
        return None

    lower = full_text.lower()

    # Find "abstract" heading
    start = lower.find('abstract')
    if start == -1:
        return None

    # Extract text after "abstract" heading
    abstract_text = full_text[start + len('abstract'):]

    # Remove leading punctuation / whitespace
    abstract_text = abstract_text.lstrip(':\n\r —-–')

    # Stop at next major section heading
    stop_keywords = [
        '\n1 ', '\n1.', '\n1\t',
        '\nintroduction',
        '\nkeywords', '\nkey words', '\nkeyword',
        '\nindex terms', '\nindex term',
        '\n2 ', '\n2.', '\n2\t',
        '\nacknowledg',
    ]
    end = len(abstract_text)
    for kw in stop_keywords:
        idx = abstract_text.lower().find(kw)
        if 0 < idx < end:
            end = idx

    abstract = abstract_text[:end].strip()

    # Clean whitespace
    abstract = re.sub(r'\s+', ' ', abstract).strip()

    # Validate — abstract should be at least 30 words
    if len(abstract.split()) < 30:
        return None

    # Truncate to 400 words max
    words = abstract.split()
    if len(words) > 400:
        abstract = ' '.join(words[:400])

    return abstract


def get_abstract_from_pdf(pdf_file):
    """
    Full pipeline: PDF file → abstract string.
    Returns: (abstract_string, error_message)
    On success: (abstract, None)
    On failure: (None, error_message)
    """
    # Step 1: Extract full text
    full_text = extract_text_from_pdf(pdf_file)

    if full_text is None:
        return None, (
            'Could not read the PDF file. '
            'Please make sure it is a text-based PDF '
            '(not a scanned image).'
        )

    if len(full_text.strip()) < 100:
        return None, 'PDF appears to be empty or unreadable.'

    # Step 2: Extract abstract section
    abstract = extract_abstract(full_text)

    if abstract is None:
        return None, (
            'Could not automatically detect the abstract section. '
            'Please paste the abstract manually in the text box.'
        )

    return abstract, None
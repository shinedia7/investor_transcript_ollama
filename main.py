import os
import sys
import subprocess
import re
import logging
from typing import Optional, List
from PyPDF2 import PdfReader
from PyPDF2.errors import PdfReadError
from fpdf import FPDF

# Configure logging
logging.basicConfig(level=logging.INFO)


class PDFTextExtractor:
    """
    Extracts text from text-based PDF files.
    Handles multi-page PDFs and ensures extracted text is not empty.
    """

    def extract_text(self, file_path: str) -> str:
        """
        Extracts and concatenates text from all pages of a PDF.

        Args:
            file_path (str): Path to the PDF file.

        Returns:
            str: Extracted text from the PDF.

        Raises:
            ValueError: If the PDF is not text-based or contains no extractable text.
        """
        text: str = ""
        try:
            with open(file_path, 'rb') as file:
                reader: PdfReader = PdfReader(file)
                for page in reader.pages:
                    page_text = page.extract_text() or ""
                    text += page_text + "\n"
        except PdfReadError:
            raise ValueError("The PDF file is malformed or encrypted.")

        if not text.strip():
            raise ValueError("No text found. This PDF may be a scanned image or unsupported format.")

        return text.strip()


class InvestorSummaryGenerator:
    """
    Uses a local AI model via Ollama to generate summaries of investment documents.
    Automatically chunks large documents and performs multi-step summarization.
    """

    def __init__(self, model_name: str = "mistral") -> None:
        self.model_name: str = model_name

    def generate_summary(self, text: str) -> str:
        """
        Generate a concise investor-focused summary from a large document.

        Args:
            text (str): Full extracted document text.

        Returns:
            str: A final cleaned bullet-point summary.
        """
        chunks: List[str] = self._split_text_by_sentence(text)
        logging.info("📚 Document split into %d chunks.", len(chunks))
        summary_parts: List[str] = []

        for idx, chunk in enumerate(chunks):
            prompt: str = self._chunk_prompt(chunk)
            try:
                result = subprocess.run(
                    ["ollama", "run", self.model_name],
                    input=prompt,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    check=True
                )
                summary_parts.append(result.stdout.strip())
            except subprocess.CalledProcessError as e:
                logging.error("Error summarizing chunk %d: %s", idx + 1, e)
                summary_parts.append(f"Error generating summary for chunk {idx + 1}: {e}")

        combined_summary: str = "\n".join(summary_parts)
        final_prompt: str = self._final_prompt(combined_summary)

        try:
            result = subprocess.run(
                ["ollama", "run", self.model_name],
                input=final_prompt,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                check=True
            )
            return result.stdout.strip()
        except subprocess.CalledProcessError as e:
            logging.error("Error generating final summary: %s", e)
            return f"Error generating final summary: {e}"

    def _chunk_prompt(self, chunk: str) -> str:
        """Formats a single chunk prompt for investor-focused summarization."""
        return (
            "You are an AI assistant helping investors evaluate a company. Based on the following transcript, extract:\n\n"
            "- Future growth prospects\n"
            "- Key business changes\n"
            "- Strategic triggers or catalysts\n"
            "- Material events impacting next year's earnings\n\n"
            f"Transcript:\n{self._sanitize_text(chunk)}\n\n"
            "Return a clear bullet-point summary."
        )

    def _final_prompt(self, combined_summary: str) -> str:
        """Formats the final summary prompt by consolidating all partial summaries."""
        return (
            "You are an AI assistant helping investors evaluate a company. "
            "Here are partial summaries of different sections of a company's transcript. "
            "Please consolidate them into a single, clear, non-redundant bullet-point summary, covering:\n"
            "- Future growth prospects\n"
            "- Key business changes\n"
            "- Strategic triggers or catalysts\n"
            "- Material events impacting next year's earnings\n\n"
            f"Partial Summaries:\n{self._sanitize_text(combined_summary)}\n\n"
            "Return a clean, final summary for investors."
        )

    def _split_text_by_sentence(self, text: str, min_size: int = 4096, max_size: int = 8192) -> List[str]:
        """
        Split a long text into manageable chunks based on sentence boundaries.

        Args:
            text (str): The full input text.
            min_size (int): Minimum chunk size in characters.
            max_size (int): Maximum chunk size in characters.

        Returns:
            List[str]: List of sentence-based chunks.
        """
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks: List[str] = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) + 1 <= max_size:
                current_chunk += sentence + " "
            else:
                if len(current_chunk) >= min_size:
                    chunks.append(current_chunk.strip())
                    current_chunk = sentence + " "
                else:
                    current_chunk += sentence + " "

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        return chunks

    def _sanitize_text(self, text: str) -> str:
        """Cleans and normalizes text characters."""
        return text.replace("–", "-").replace("’", "'").replace("“", '"').replace("”", '"').strip()


class PDFSummaryWriter:
    """
    Writes a provided summary into a well-formatted PDF.
    """

    def __init__(self) -> None:
        self.pdf: FPDF = FPDF()
        self.pdf.set_auto_page_break(auto=True, margin=15)
        self.pdf.set_font("Arial", size=12)

    def write_summary_to_pdf(self, summary_text: str, output_path: str) -> None:
        """
        Write the summary text into a new PDF file.

        Args:
            summary_text (str): The bullet-point summary to write.
            output_path (str): Destination path for the output PDF.
        """
        sanitized_text = summary_text.replace("–", "-").replace("’", "'").replace("“", '"').replace("”", '"')
        self.pdf.add_page()
        for line in sanitized_text.strip().split("\n"):
            self.pdf.multi_cell(0, 10, line.strip())
        try:
            self.pdf.output(output_path)
            logging.info("✅ PDF summary saved at: %s", output_path)
        except Exception as e:
            logging.error("❌ Failed to save PDF: %s", e)


def summarize_pdf(file_path: str) -> Optional[str]:
    """
    Complete pipeline: extract PDF text, summarize it, and write a new summary PDF.

    Args:
        file_path (str): Path to the input PDF file.

    Returns:
        Optional[str]: Path to the summary PDF, or None if failed.
    """
    if not file_path.lower().endswith(".pdf"):
        logging.error("❌ Only PDF files are supported.")
        return None

    logging.info("📄 Reading %s...", file_path)
    try:
        text: str = extractor.extract_text(file_path)
    except Exception as e:
        logging.error("❌ Failed to extract text: %s", e)
        return None

    logging.info("🧠 Summarizing with local model via Ollama...")
    summary: str = summarizer.generate_summary(text)

    output_path: str = os.path.splitext(file_path)[0] + "_Summary.pdf"
    writer.write_summary_to_pdf(summary, output_path)

    return output_path


# Instantiate components once for reuse
extractor: PDFTextExtractor = PDFTextExtractor()
summarizer: InvestorSummaryGenerator = InvestorSummaryGenerator()
writer: PDFSummaryWriter = PDFSummaryWriter()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python main.py <input_file.pdf>")
    else:
        summarize_pdf(sys.argv[1])

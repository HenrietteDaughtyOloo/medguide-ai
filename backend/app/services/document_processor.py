"""
Advanced document processing utilities for medical text.
Handles cleaning, preprocessing, metadata extraction, and intelligent chunking.
"""
import re
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class MedicalDocument:
    """Structured medical document with metadata"""
    text: str
    source_file: str
    file_path: str
    doc_type: str = "medication_label"
    medication_name: str = ""
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        if not self.medication_name:
            self.medication_name = self._extract_medication_name()
    
    def _extract_medication_name(self) -> str:
        """Extract medication name from filename or content"""
        # Try filename first
        name = Path(self.source_file).stem.replace("_label", "").replace("_", " ").title()
        return name


class MedicalTextCleaner:
    """Clean and preprocess medical text"""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean medical text while preserving important information"""
        if not text:
            return ""
        
        # Remove excessive whitespace while preserving paragraph breaks
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        
        # Remove special characters but keep medical symbols
        # Keep: %, /, -, numbers, periods for dosages
        text = re.sub(r'[^\w\s\.\,\;\:\-\%\/\(\)\[\]]', '', text)
        
        # Normalize common medical abbreviations
        text = text.replace('mg/kg', 'milligrams per kilogram')
        text = text.replace('mcg', 'micrograms')
        
        return text.strip()
    
    @staticmethod
    def extract_sections(text: str) -> Dict[str, str]:
        """Extract common sections from medical labels"""
        sections = {}
        
        # Common section headers in medication labels
        headers = [
            "side effects", "adverse reactions", "warnings", "precautions",
            "contraindications", "dosage", "administration", "indications",
            "drug interactions", "overdosage", "clinical pharmacology"
        ]
        
        text_lower = text.lower()
        for header in headers:
            # Find section using various patterns
            patterns = [
                f"{header}:",
                f"{header}\n",
                f"**{header}**",
                f"{header.upper()}:"
            ]
            
            for pattern in patterns:
                if pattern.lower() in text_lower:
                    start = text_lower.find(pattern.lower())
                    # Find next section or end
                    end = len(text)
                    for other_header in headers:
                        if other_header != header:
                            pos = text_lower.find(other_header, start + len(pattern))
                            if pos > start and pos < end:
                                end = pos
                    
                    section_text = text[start:end].strip()
                    if section_text:
                        sections[header] = section_text
                    break
        
        return sections


class MedicalTextChunker:
    """Intelligent chunking for medical documents"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Use RecursiveCharacterTextSplitter for better semantic chunking
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=[
                "\n\n",  # Paragraph breaks
                "\n",    # Line breaks
                ". ",    # Sentences
                ", ",    # Clauses
                " ",     # Words
                ""       # Characters
            ],
            is_separator_regex=False
        )
    
    def chunk_document(self, doc: MedicalDocument) -> List[Dict[str, Any]]:
        """
        Chunk a medical document with intelligent splitting and metadata preservation
        """
        chunks = []
        
        # Clean the text first
        cleaned_text = MedicalTextCleaner.clean_text(doc.text)
        
        # Extract sections for better context
        sections = MedicalTextCleaner.extract_sections(cleaned_text)
        
        # If we have sections, chunk each section separately
        if sections:
            chunk_idx = 0
            for section_name, section_text in sections.items():
                section_chunks = self.splitter.split_text(section_text)
                
                for i, chunk_text in enumerate(section_chunks):
                    chunks.append({
                        "id": f"{doc.source_file}-{chunk_idx}",
                        "text": chunk_text,
                        "source_file": doc.source_file,
                        "file_path": doc.file_path,
                        "medication_name": doc.medication_name,
                        "chunk_index": chunk_idx,
                        "section": section_name,
                        "section_chunk_index": i,
                        "doc_type": doc.doc_type,
                        "metadata": {
                            **doc.metadata,
                            "section": section_name,
                            "medication_name": doc.medication_name
                        }
                    })
                    chunk_idx += 1
        else:
            # No clear sections, chunk the entire document
            text_chunks = self.splitter.split_text(cleaned_text)
            
            for i, chunk_text in enumerate(text_chunks):
                chunks.append({
                    "id": f"{doc.source_file}-{i}",
                    "text": chunk_text,
                    "source_file": doc.source_file,
                    "file_path": doc.file_path,
                    "medication_name": doc.medication_name,
                    "chunk_index": i,
                    "section": "full_document",
                    "doc_type": doc.doc_type,
                    "metadata": {
                        **doc.metadata,
                        "medication_name": doc.medication_name
                    }
                })
        
        return chunks


def load_and_process_documents(source_dir: Path) -> List[MedicalDocument]:
    """Load all documents from source directory and create MedicalDocument objects"""
    documents = []
    
    for file_path in sorted(source_dir.glob("*.txt")):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read().strip()
            
            if text:
                doc = MedicalDocument(
                    text=text,
                    source_file=file_path.name,
                    file_path=str(file_path),
                    doc_type="medication_label"
                )
                documents.append(doc)
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            continue
    
    return documents


def create_chunks_from_documents(
    documents: List[MedicalDocument],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Dict[str, Any]]:
    """Process documents into chunks with metadata"""
    chunker = MedicalTextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    
    all_chunks = []
    for doc in documents:
        doc_chunks = chunker.chunk_document(doc)
        all_chunks.extend(doc_chunks)
    
    print(f"Created {len(all_chunks)} chunks from {len(documents)} documents")
    return all_chunks

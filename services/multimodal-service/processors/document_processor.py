import os
import fitz  # PyMuPDF
from PIL import Image
import pytesseract
from docx import Document
import pandas as pd
from typing import Dict, Any, List
import tempfile
import json

class DocumentProcessor:
    def __init__(self):
        self.supported_formats = ['.pdf', '.docx', '.txt', '.csv', '.xlsx']
        
    async def process(self, file_path: str, task: str) -> Dict[str, Any]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_extension = os.path.splitext(file_path)[1].lower()
        
        if file_extension not in self.supported_formats:
            raise ValueError(f"Unsupported file format: {file_extension}")
        
        if task == "extract_text":
            return await self._extract_text(file_path, file_extension)
        elif task == "analyze":
            return await self._analyze_document(file_path, file_extension)
        elif task == "extract_metadata":
            return await self._extract_metadata(file_path, file_extension)
        elif task == "extract_tables":
            return await self._extract_tables(file_path, file_extension)
        else:
            raise ValueError(f"Unsupported task: {task}")
    
    async def _extract_text(self, file_path: str, file_extension: str) -> Dict[str, Any]:
        """Extract text content from document"""
        
        text_content = ""
        page_count = 0
        
        if file_extension == '.pdf':
            text_content, page_count = await self._extract_pdf_text(file_path)
        elif file_extension == '.docx':
            text_content = await self._extract_docx_text(file_path)
        elif file_extension == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                text_content = f.read()
        elif file_extension in ['.csv', '.xlsx']:
            text_content = await self._extract_spreadsheet_text(file_path, file_extension)
        
        return {
            "output": {
                "text": text_content,
                "character_count": len(text_content),
                "word_count": len(text_content.split()),
                "page_count": page_count,
                "file_type": file_extension[1:],
                "extraction_method": "direct_text"
            }
        }
    
    async def _extract_pdf_text(self, file_path: str) -> tuple:
        """Extract text from PDF using PyMuPDF"""
        
        doc = fitz.open(file_path)
        text_content = ""
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text_content += page.get_text()
            text_content += "\n\n"  # Page separator
        
        doc.close()
        return text_content.strip(), len(doc)
    
    async def _extract_docx_text(self, file_path: str) -> str:
        """Extract text from DOCX file"""
        
        doc = Document(file_path)
        text_content = ""
        
        for paragraph in doc.paragraphs:
            text_content += paragraph.text + "\n"
        
        # Extract text from tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    text_content += cell.text + " "
                text_content += "\n"
        
        return text_content.strip()
    
    async def _extract_spreadsheet_text(self, file_path: str, file_extension: str) -> str:
        """Extract text from CSV/Excel files"""
        
        if file_extension == '.csv':
            df = pd.read_csv(file_path)
        else:  # .xlsx
            df = pd.read_excel(file_path)
        
        # Convert dataframe to text representation
        text_content = f"Spreadsheet with {len(df)} rows and {len(df.columns)} columns\n\n"
        text_content += f"Columns: {', '.join(df.columns)}\n\n"
        
        # Add sample data (first 5 rows)
        text_content += "Sample data:\n"
        text_content += df.head().to_string(index=False)
        
        return text_content
    
    async def _analyze_document(self, file_path: str, file_extension: str) -> Dict[str, Any]:
        """Comprehensive document analysis"""
        
        # Extract text first
        text_result = await self._extract_text(file_path, file_extension)
        text_content = text_result["output"]["text"]
        
        # Basic text analysis
        sentences = text_content.split('.')
        paragraphs = text_content.split('\n\n')
        
        # Extract key information
        analysis = {
            "text_stats": {
                "character_count": len(text_content),
                "word_count": len(text_content.split()),
                "sentence_count": len([s for s in sentences if s.strip()]),
                "paragraph_count": len([p for p in paragraphs if p.strip()]),
                "avg_words_per_sentence": len(text_content.split()) / max(len(sentences), 1),
                "avg_sentences_per_paragraph": len(sentences) / max(len(paragraphs), 1)
            },
            "document_info": {
                "file_type": file_extension[1:],
                "file_size_mb": os.path.getsize(file_path) / (1024 * 1024),
                "page_count": text_result["output"].get("page_count", 1)
            },
            "content_preview": text_content[:500] + "..." if len(text_content) > 500 else text_content,
            "extracted_entities": await self._extract_simple_entities(text_content),
            "language_detected": "en",  # Simplified - could use langdetect
            "readability_score": await self._calculate_readability(text_content)
        }
        
        return {
            "output": analysis
        }
    
    async def _extract_simple_entities(self, text: str) -> Dict[str, List[str]]:
        """Simple entity extraction using patterns"""
        
        import re
        
        entities = {
            "emails": re.findall(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text),
            "urls": re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text),
            "phone_numbers": re.findall(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', text),
            "dates": re.findall(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b', text),
            "numbers": re.findall(r'\b\d+\.?\d*\b', text)[:10]  # Limit to first 10
        }
        
        # Remove empty lists
        entities = {k: v for k, v in entities.items() if v}
        
        return entities
    
    async def _calculate_readability(self, text: str) -> float:
        """Simple readability score (Flesch Reading Ease approximation)"""
        
        if not text.strip():
            return 0.0
        
        sentences = len([s for s in text.split('.') if s.strip()])
        words = len(text.split())
        syllables = sum([self._count_syllables(word) for word in text.split()])
        
        if sentences == 0 or words == 0:
            return 0.0
        
        # Simplified Flesch Reading Ease formula
        score = 206.835 - (1.015 * (words / sentences)) - (84.6 * (syllables / words))
        return max(0, min(100, score))
    
    def _count_syllables(self, word: str) -> int:
        """Simple syllable counting"""
        
        word = word.lower()
        vowels = "aeiouy"
        syllable_count = 0
        previous_was_vowel = False
        
        for char in word:
            is_vowel = char in vowels
            if is_vowel and not previous_was_vowel:
                syllable_count += 1
            previous_was_vowel = is_vowel
        
        # Handle silent e
        if word.endswith('e') and syllable_count > 1:
            syllable_count -= 1
        
        return max(1, syllable_count)
    
    async def _extract_metadata(self, file_path: str, file_extension: str) -> Dict[str, Any]:
        """Extract document metadata"""
        
        metadata = {
            "file_info": {
                "filename": os.path.basename(file_path),
                "file_size": os.path.getsize(file_path),
                "file_extension": file_extension,
                "creation_time": os.path.getctime(file_path),
                "modification_time": os.path.getmtime(file_path)
            }
        }
        
        if file_extension == '.pdf':
            doc = fitz.open(file_path)
            pdf_metadata = doc.metadata
            metadata["pdf_metadata"] = {
                "title": pdf_metadata.get("title", ""),
                "author": pdf_metadata.get("author", ""),
                "subject": pdf_metadata.get("subject", ""),
                "creator": pdf_metadata.get("creator", ""),
                "producer": pdf_metadata.get("producer", ""),
                "creation_date": pdf_metadata.get("creationDate", ""),
                "modification_date": pdf_metadata.get("modDate", ""),
                "page_count": len(doc)
            }
            doc.close()
        
        elif file_extension == '.docx':
            doc = Document(file_path)
            core_props = doc.core_properties
            metadata["docx_metadata"] = {
                "title": core_props.title or "",
                "author": core_props.author or "",
                "subject": core_props.subject or "",
                "created": str(core_props.created) if core_props.created else "",
                "modified": str(core_props.modified) if core_props.modified else "",
                "last_modified_by": core_props.last_modified_by or ""
            }
        
        return {
            "output": metadata
        }
    
    async def _extract_tables(self, file_path: str, file_extension: str) -> Dict[str, Any]:
        """Extract tables from documents"""
        
        tables = []
        
        if file_extension == '.pdf':
            # For PDF table extraction, we'd typically use libraries like tabula-py
            # For now, we'll provide a placeholder
            tables = [{"note": "PDF table extraction requires additional libraries like tabula-py"}]
        
        elif file_extension == '.docx':
            doc = Document(file_path)
            for i, table in enumerate(doc.tables):
                table_data = []
                for row in table.rows:
                    row_data = [cell.text.strip() for cell in row.cells]
                    table_data.append(row_data)
                
                tables.append({
                    "table_id": i + 1,
                    "rows": len(table_data),
                    "columns": len(table_data[0]) if table_data else 0,
                    "data": table_data[:5]  # First 5 rows only
                })
        
        elif file_extension in ['.csv', '.xlsx']:
            if file_extension == '.csv':
                df = pd.read_csv(file_path)
            else:
                df = pd.read_excel(file_path)
            
            tables.append({
                "table_id": 1,
                "rows": len(df),
                "columns": len(df.columns),
                "column_names": df.columns.tolist(),
                "data_types": df.dtypes.astype(str).to_dict(),
                "sample_data": df.head().to_dict('records')
            })
        
        return {
            "output": {
                "tables_found": len(tables),
                "tables": tables
            }
        }
    
    async def extract_images_from_pdf(self, file_path: str) -> Dict[str, Any]:
        """Extract images from PDF documents"""
        
        doc = fitz.open(file_path)
        images = []
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            image_list = page.get_images()
            
            for img_index, img in enumerate(image_list):
                xref = img[0]
                pix = fitz.Pixmap(doc, xref)
                
                if pix.n - pix.alpha < 4:  # GRAY or RGB
                    # Save image temporarily
                    img_data = pix.tobytes("png")
                    
                    images.append({
                        "page": page_num + 1,
                        "image_index": img_index + 1,
                        "width": pix.width,
                        "height": pix.height,
                        "colorspace": pix.colorspace.name if pix.colorspace else "unknown",
                        "size_bytes": len(img_data)
                    })
                
                pix = None
        
        doc.close()
        
        return {
            "output": {
                "images_found": len(images),
                "images": images
            }
        }
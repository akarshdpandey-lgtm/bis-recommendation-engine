"""
BIS SP 21 PDF Parser
Extracts text from BIS standard documents with metadata preservation.
"""

import fitz  # PyMuPDF
import os
import re
import json
from typing import List, Dict, Optional
from pathlib import Path


class BISPDFParser:
    """Parser specifically designed for BIS SP 21 Building Materials standards."""
    
    def __init__(self, pdf_dir: str = "data/raw"):
        self.pdf_dir = Path(pdf_dir)
        self.standards = []
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract all text from a PDF file."""
        doc = fitz.open(pdf_path)
        full_text = ""
        for page_num, page in enumerate(doc):  # type: ignore
            text = page.get_text("text")
            full_text += f"\n--- PAGE {page_num + 1} ---\n{text}"
        doc.close()
        return full_text
    
    def parse_all_pdfs(self) -> str:
        """Parse all PDFs in the data directory."""
        all_text = ""
        pdf_files = list(self.pdf_dir.glob("*.pdf"))
        
        if not pdf_files:
            print(f"No PDF files found in {self.pdf_dir}")
            return all_text
        
        for pdf_file in pdf_files:
            print(f"Parsing: {pdf_file.name}")
            text = self.extract_text_from_pdf(str(pdf_file))
            all_text += text + "\n\n"
        
        return all_text
    
    def extract_standards_from_text(self, text: str) -> List[Dict]:
        """
        Extract individual BIS standards from the parsed text.
        Each standard typically has: IS number, title, scope/description, category.
        """
        standards = []
        
        # Pattern to match IS standard numbers like "IS 269", "IS 269 : 2015", etc.
        # BIS standards follow patterns like "IS XXXXX : YYYY" or "IS XXXXX"
        pattern = r'(?:IS\s+\d+(?:\s*:\s*\d{4})?(?:\s*\([^)]*\))?)'
        
        # Split text into chunks around IS standard references
        lines = text.split('\n')
        current_standard = None
        current_text = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check if this line starts a new standard entry
            is_match = re.match(
                r'^(IS\s+\d+(?:\s*:\s*\d{4})?(?:\s*\([^)]*\))?)\s*(.*)',
                line
            )
            
            if is_match:
                # Save previous standard
                if current_standard and current_text:
                    standards.append({
                        'standard_number': current_standard,
                        'content': ' '.join(current_text),
                        'raw_text': '\n'.join(current_text)
                    })
                
                current_standard = is_match.group(1).strip()
                remaining = is_match.group(2).strip()
                current_text = [remaining] if remaining else []
            elif current_standard:
                current_text.append(line)
        
        # Don't forget last standard
        if current_standard and current_text:
            standards.append({
                'standard_number': current_standard,
                'content': ' '.join(current_text),
                'raw_text': '\n'.join(current_text)
            })
        
        self.standards = standards
        return standards
    
    def parse_standards_structured(self, text: str) -> List[Dict]:
        """
        More structured parsing that tries to extract:
        - Standard number (IS XXXX : YYYY)
        - Title
        - Scope/Description
        - Category (Cement, Steel, Concrete, etc.)
        """
        standards = []
        
        # More comprehensive regex for BIS standards
        # Matches patterns like "IS 269 : 2015 Ordinary Portland cement — Specification"
        standard_pattern = re.compile(
            r'(IS\s+\d+(?:\s*\(.*?\))?(?:\s*:\s*\d{4})?)\s*[—\-:]\s*(.*?)(?=IS\s+\d+|\Z)',
            re.DOTALL
        )
        
        matches = standard_pattern.finditer(text)
        
        for match in matches:
            std_number = match.group(1).strip()
            content = match.group(2).strip()
            
            # Try to extract title (first sentence or line)
            title_match = re.match(r'^([^\n.]+[.\n])', content)
            title = title_match.group(1).strip() if title_match else content[:200]
            
            # Categorize based on keywords
            category = self._categorize_standard(content, title)
            
            standards.append({
                'standard_number': std_number,
                'title': title,
                'description': content[:2000],  # Limit description length
                'category': category,
                'full_text': content
            })
        
        self.standards = standards
        return standards
    
    def _categorize_standard(self, content: str, title: str) -> str:
        """Categorize a standard into building material categories."""
        text = (content + " " + title).lower()
        
        categories = {
            'Cement': ['cement', 'portland', 'clinker', 'pozzolana', 'slag cement'],
            'Steel': ['steel', 'reinforcement', 'rebar', 'tmt', 'mild steel',
                      'structural steel', 'wire rod', 'steel bar'],
            'Concrete': ['concrete', 'rmc', 'ready mixed', 'admixture',
                        'superplasticizer', 'curing'],
            'Aggregates': ['aggregate', 'sand', 'gravel', 'crushed stone',
                          'coarse aggregate', 'fine aggregate'],
            'Bricks': ['brick', 'fly ash brick', 'clay brick', 'masonry',
                      'building block', 'concrete block'],
            'Timber': ['timber', 'wood', 'plywood', 'lumber'],
            'Tiles': ['tile', 'ceramic', 'vitrified', 'flooring tile'],
            'Pipes': ['pipe', 'pvc pipe', 'gi pipe', 'drainage', 'sewage pipe'],
            'Paints & Coatings': ['paint', 'coating', 'primer', 'varnish',
                                  'waterproofing'],
            'Glass': ['glass', 'tempered glass', 'laminated glass'],
            'Roofing': ['roofing', 'roof', 'asbestos', 'corrugated sheet'],
            'Lime & Mortar': ['lime', 'mortar', 'plaster', 'gypsum'],
            'Waterproofing': ['waterproof', 'damp proof', 'membrane',
                             'sealant'],
            'Doors & Windows': ['door', 'window', 'shutter', 'frame'],
            'Electrical': ['electrical', 'wiring', 'cable', 'switch',
                          'conduit'],
        }
        
        for category, keywords in categories.items():
            for keyword in keywords:
                if keyword in text:
                    return category
        
        return 'General Building Materials'
    
    def save_parsed_standards(self, output_path: str = "data/processed/standards.json"):
        """Save parsed standards to JSON."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.standards, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(self.standards)} standards to {output_path}")
    
    def run(self) -> List[Dict]:
        """Complete parsing pipeline."""
        print("=" * 60)
        print("BIS PDF Parser - Starting")
        print("=" * 60)
        
        raw_text = self.parse_all_pdfs()
        
        if not raw_text:
            print("No text extracted. Check PDF directory.")
            return []
        
        # Save raw text for debugging
        os.makedirs("data/processed", exist_ok=True)
        with open("data/processed/raw_text.txt", 'w', encoding='utf-8') as f:
            f.write(raw_text)
        
        # Try structured parsing first
        standards = self.parse_standards_structured(raw_text)
        
        # If structured parsing didn't work well, fall back to simpler parsing
        if len(standards) < 10:
            print("Structured parsing found few standards, trying alternate parsing...")
            standards = self.extract_standards_from_text(raw_text)
        
        self.standards = standards
        self.save_parsed_standards()
        
        print(f"\nExtracted {len(standards)} standards")
        print("=" * 60)
        
        return standards


if __name__ == "__main__":
    parser = BISPDFParser()
    standards = parser.run()
    
    # Print first 5 standards as sample
    for i, std in enumerate(standards[:5]):
        print(f"\n--- Standard {i+1} ---")
        print(f"Number: {std.get('standard_number', 'N/A')}")
        print(f"Title: {std.get('title', 'N/A')[:100]}")
        print(f"Category: {std.get('category', 'N/A')}")
"""
Intelligent Chunking Strategy for BIS Standards.

Strategy: Standard-aware chunking that preserves the integrity of each
BIS standard while creating overlapping chunks for better retrieval.
"""

import json
import re
from typing import List, Dict
from pathlib import Path


class BISChunker:
    """
    Multi-strategy chunker optimized for BIS standards documents.
    
    Strategies:
    1. Standard-level chunks: One chunk per standard (best for direct matching)
    2. Section-level chunks: Break large standards into sections
    3. Enriched chunks: Add metadata and category info for better retrieval
    """
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        strategy: str = "enriched"
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy
    
    def chunk_standards(self, standards: List[Dict]) -> List[Dict]:
        """Main chunking method - delegates to appropriate strategy."""
        if self.strategy == "standard_level":
            return self._standard_level_chunks(standards)
        elif self.strategy == "section_level":
            return self._section_level_chunks(standards)
        elif self.strategy == "enriched":
            return self._enriched_chunks(standards)
        else:
            return self._enriched_chunks(standards)
    
    def _standard_level_chunks(self, standards: List[Dict]) -> List[Dict]:
        """One chunk per standard - simplest approach."""
        chunks = []
        for i, std in enumerate(standards):
            std_num = std.get('standard_number', f'UNKNOWN_{i}')
            title = std.get('title', '')
            description = std.get('description', std.get('content', ''))
            category = std.get('category', 'General')
            
            chunk_text = f"Standard: {std_num}\nTitle: {title}\nCategory: {category}\nDescription: {description}"
            
            chunks.append({
                'chunk_id': f"std_{i}",
                'standard_number': std_num,
                'title': title,
                'category': category,
                'text': chunk_text,
                'metadata': {
                    'source': 'BIS SP 21',
                    'standard_number': std_num,
                    'category': category,
                    'chunk_type': 'standard_level'
                }
            })
        
        return chunks
    
    def _section_level_chunks(self, standards: List[Dict]) -> List[Dict]:
        """Break large standards into smaller section-level chunks."""
        chunks = []
        chunk_counter = 0
        
        for i, std in enumerate(standards):
            std_num = std.get('standard_number', f'UNKNOWN_{i}')
            title = std.get('title', '')
            category = std.get('category', 'General')
            full_text = std.get('full_text', std.get('description',
                                                      std.get('content', '')))
            
            # If text is short enough, keep as single chunk
            if len(full_text) <= self.chunk_size:
                chunk_text = (
                    f"Standard: {std_num}\nTitle: {title}\n"
                    f"Category: {category}\n{full_text}"
                )
                chunks.append({
                    'chunk_id': f"chunk_{chunk_counter}",
                    'standard_number': std_num,
                    'title': title,
                    'category': category,
                    'text': chunk_text,
                    'metadata': {
                        'source': 'BIS SP 21',
                        'standard_number': std_num,
                        'category': category,
                        'chunk_type': 'complete'
                    }
                })
                chunk_counter += 1
            else:
                # Split into overlapping chunks
                words = full_text.split()
                words_per_chunk = self.chunk_size // 5  # Rough estimate
                
                for j in range(0, len(words), words_per_chunk - self.chunk_overlap):
                    chunk_words = words[j:j + words_per_chunk]
                    chunk_content = ' '.join(chunk_words)
                    
                    # Always prepend standard info for context
                    chunk_text = (
                        f"Standard: {std_num}\nTitle: {title}\n"
                        f"Category: {category}\n{chunk_content}"
                    )
                    
                    chunks.append({
                        'chunk_id': f"chunk_{chunk_counter}",
                        'standard_number': std_num,
                        'title': title,
                        'category': category,
                        'text': chunk_text,
                        'metadata': {
                            'source': 'BIS SP 21',
                            'standard_number': std_num,
                            'category': category,
                            'chunk_type': 'section',
                            'section_index': j // (words_per_chunk - self.chunk_overlap)
                        }
                    })
                    chunk_counter += 1
        
        return chunks
    
    def _enriched_chunks(self, standards: List[Dict]) -> List[Dict]:
        """
        Enriched chunks with additional context for better semantic matching.
        This is the BEST strategy for this use case.
        
        Each chunk contains:
        - Standard number and title
        - Category and subcategory
        - Product keywords
        - Application context
        - The original description
        """
        chunks = []
        
        for i, std in enumerate(standards):
            std_num = std.get('standard_number', f'UNKNOWN_{i}')
            title = std.get('title', '')
            category = std.get('category', 'General')
            description = std.get('description', std.get('content', ''))
            full_text = std.get('full_text', description)
            
            # Extract keywords from the content
            keywords = self._extract_keywords(title + " " + description)
            
            # Build enriched chunk text with multiple retrieval hooks
            enriched_text = self._build_enriched_text(
                std_num, title, category, description, keywords
            )
            
            chunks.append({
                'chunk_id': f"enriched_{i}",
                'standard_number': std_num,
                'title': title,
                'category': category,
                'keywords': keywords,
                'text': enriched_text,
                'original_description': description,
                'metadata': {
                    'source': 'BIS SP 21',
                    'standard_number': std_num,
                    'category': category,
                    'keywords': keywords,
                    'chunk_type': 'enriched'
                }
            })
            
            # Also create a "query-style" chunk for better matching
            query_chunk = self._create_query_style_chunk(
                i, std_num, title, category, description, keywords
            )
            chunks.append(query_chunk)
        
        return chunks
    
    def _build_enriched_text(
        self, std_num: str, title: str, category: str,
        description: str, keywords: List[str]
    ) -> str:
        """Build an enriched text representation of a standard."""
        parts = [
            f"BIS Standard Number: {std_num}",
            f"Title: {title}",
            f"Category: {category}",
            f"Keywords: {', '.join(keywords)}",
            f"Description: {description}",
            # Add common query patterns this standard should match
            f"This standard is applicable for: {title}",
            f"Products covered: {', '.join(keywords[:5])}",
        ]
        return '\n'.join(parts)
    
    def _create_query_style_chunk(
        self, index: int, std_num: str, title: str,
        category: str, description: str, keywords: List[str]
    ) -> Dict:
        """
        Create a chunk that mimics how users might query.
        This improves retrieval by matching query patterns.
        """
        # Generate potential query phrasings
        query_text = (
            f"If someone is looking for standards related to {title}, "
            f"they should refer to {std_num}. "
            f"This BIS standard covers {', '.join(keywords[:5])} "
            f"in the category of {category}. "
            f"{description[:500]}"
        )
        
        return {
            'chunk_id': f"query_style_{index}",
            'standard_number': std_num,
            'title': title,
            'category': category,
            'keywords': keywords,
            'text': query_text,
            'metadata': {
                'source': 'BIS SP 21',
                'standard_number': std_num,
                'category': category,
                'chunk_type': 'query_style'
            }
        }
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract relevant keywords from standard text."""
        text_lower = text.lower()
        
        # Building material keywords
        material_keywords = [
            'cement', 'portland', 'pozzolana', 'slag', 'opc', 'ppc',
            'steel', 'reinforcement', 'rebar', 'tmt', 'mild steel',
            'structural steel', 'wire', 'rod', 'bar', 'section',
            'concrete', 'rmc', 'ready mixed', 'precast', 'prestressed',
            'aggregate', 'sand', 'gravel', 'crushed stone', 'coarse',
            'fine aggregate',
            'brick', 'fly ash', 'clay', 'masonry', 'block',
            'timber', 'wood', 'plywood', 'particle board',
            'tile', 'ceramic', 'vitrified', 'mosaic',
            'pipe', 'pvc', 'hdpe', 'gi pipe', 'cast iron',
            'paint', 'primer', 'coating', 'distemper',
            'glass', 'tempered', 'laminated', 'float glass',
            'lime', 'mortar', 'plaster', 'gypsum', 'putty',
            'waterproofing', 'membrane', 'bitumen', 'asphalt',
            'door', 'window', 'shutter', 'aluminium',
            'roofing', 'sheet', 'corrugated', 'asbestos',
            'insulation', 'thermal', 'acoustic',
            'adhesive', 'sealant', 'grout',
            'specification', 'testing', 'method', 'code of practice',
            'compressive strength', 'tensile strength', 'flexural',
            'durability', 'fire resistance', 'water absorption',
        ]
        
        found_keywords = []
        for kw in material_keywords:
            if kw in text_lower:
                found_keywords.append(kw)
        
        return list(set(found_keywords))[:15]  # Limit to 15 keywords
    
    def save_chunks(self, chunks: List[Dict],
                    output_path: str = "data/processed/chunks.json"):
        """Save chunks to JSON file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(chunks)} chunks to {output_path}")
    
    def run(self, standards: List[Dict]) -> List[Dict]:
        """Run the chunking pipeline."""
        print(f"\nChunking {len(standards)} standards with strategy: {self.strategy}")
        chunks = self.chunk_standards(standards)
        self.save_chunks(chunks)
        print(f"Created {len(chunks)} chunks")
        return chunks


if __name__ == "__main__":
    # Load parsed standards
    with open("data/processed/standards.json", 'r') as f:
        standards = json.load(f)
    
    chunker = BISChunker(strategy="enriched")
    chunks = chunker.run(standards)
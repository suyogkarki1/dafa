"""Document processing: loading, cleaning and structure-aware chunking of Nepali statutes.

Chunking strategy
-----------------
1. Pages of one PDF are joined so a section that crosses a page break stays whole.
2. Page furniture and amendment marks (♦ ⊕ ∇ ...) are removed from the text.
   The marks are not thrown away: a chunk that contained one gets ``amended=True``.
3. The text is cut into *sections* ("14. Title: ...") and tagged with its chapter.
4. A short section is one chunk. A long section is split on sub-sections
   "(1) (2) ..." first, then paragraphs and sentences.
5. EVERY chunk starts with a header, continuation pieces included:
       "Narcotic Drugs (Control) Act, 2033, Section 14 (continued): Penalty"
6. Each chunk carries metadata (act, section, chapter, pages, type, amended ...)
   that the reranker and the UI use.
"""
import bisect
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    WebBaseLoader,
    PyPDFLoader,
    TextLoader,
    PyPDFDirectoryLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Amendment marks used by the Nepal Law Commission PDFs.
AMEND_MARKS = "♦♥♣♠⊕⊗⊙∇Ω∞∝◊●■□▪†‡§¤"
_MARK_CLASS = re.escape(AMEND_MARKS) + "\ue000-\uf8ff"  # also private-use glyphs (e.g. \uf6db)
_AMEND_RE = re.compile(f"[{_MARK_CLASS}]")
# footnote lines such as "♣ Inserted by third Amendment." or "∝ Deleted by second Amendment."
_FOOTNOTE_RE = re.compile(rf"(?m)^[ \t]*[{_MARK_CLASS}][^\n]*\n?")

# "14. Title of section:"  (number and title may be split over lines; the
# title may wrap onto one extra line). Section numbers may carry a letter (12A).
_SECTION_RE = re.compile(
    rf"(?m)^[ \t]*[{_MARK_CLASS}]*[ \t]*(\d{{1,4}})([A-Za-z]?)[ \t]*\.[ \t]*\n?[ \t]*"
    r"([A-Z\"“(][^:\n]{2,140}(?:\n[^:\n]{1,100})?)[ \t]*:[ \t]*"
)
_CHAPTER_RE = re.compile(
    r"(?m)^[ \t]*(?:Chapter|CHAPTER)[ \t]*[-–]?[ \t]*(\d{1,3}[A-Za-z]?)[ \t]*\n[ \t]*([^\n]{3,120})"
)
_SUBSECTION_RE = re.compile(r"(?m)^\s*\((\d{1,3})\)")

# Friendly names for files whose names are truncated or informal.
ACT_NAMES: Dict[str, str] = {
    "children": "Act Relating to Children, 2018",
    "sentencing": "Criminal Offences (Sentencing and Administration) Act, 2017",
    "narcotic": "Narcotic Drugs (Control) Act, 2033",
    "penal": "National Penal (Code) Act, 2017",
    "procedure": "National Criminal Procedure (Code) Act, 2017",
    "civil": "National Civil (Code) Act, 2017",
    "constitution": "Constitution of Nepal (Second Amendment), 2020",
}

# chunk_type rules, first match wins.
# Title is about a punishment itself ("Punishment for ...", "Penalties", "Sentence ...").
# "Power to remit punishment" does not match: the word must lead the title or follow "for".
_PENALTY_TITLE = re.compile(
    r"^\s*(?:punishments?|penalt(?:y|ies)|sentences?|fines?)\b|"
    r"\b(?:punishment|penalty|penalties|sentence|fine)\s+for\b", re.I)
# Body states an actual sentence: a term of imprisonment or an amount of fine,
# or life imprisonment / death. Mere references ("punishable under this Act") do not count.
_PENALTY_BODY = re.compile(
    r"(?:imprisonment|fine|sentence)\b[^.;]{0,100}?\b(?:years?|months?|days?|rupees?|life)\b|"
    r"\blife imprisonment\b|\bdeath (?:sentence|penalty)\b|"
    r"\bfine (?:not exceeding|of|up ?to|from|equal)\b", re.I)
_ADMIN_TITLE = re.compile(
    r"appoint|committee|office\b|officer|fund\b|power|duty|duties|delegat|register|authority|"
    r"commission|rules|regulation|repeal|saving|prescribed|miscellaneous|board", re.I
)
_PROC_TITLE = re.compile(
    r"procedure|investigat|trial|appeal|petition|complaint|arrest|custody|hearing|"
    r"evidence|onus|court|prosecut|warrant|search|seiz|limitation", re.I
)


class DocumentProcessor:
    """Handles document loading and structure-aware chunking"""

    MIN_CHARS = 40  # drop bodies shorter than this (blank pages, stray headers)

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Used only inside long sections: sub-sections first, then paragraphs, sentences.
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=min(chunk_overlap, chunk_size // 4),
            separators=[
                r"\n(?=\(\d{1,3}\)\s)",
                r"\n(?=\([a-zA-Z]{1,3}\)\s)",
                r"\n\n",
                r"\n",
                r"\.\s",
                r";\s",
                r"\s",
                r"",
            ],
            is_separator_regex=True,
            add_start_index=True,
        )

    # ---------- loading ----------

    def load_from_url(self, url: str) -> List[Document]:
        """Load document(s) from a URL"""
        return WebBaseLoader(url).load()

    def load_from_pdf_dir(self, directory: Union[str, Path]) -> List[Document]:
        """Load documents from all PDFs inside a directory"""
        return PyPDFDirectoryLoader(str(directory)).load()

    def load_from_txt(self, file_path: Union[str, Path]) -> List[Document]:
        """Load document(s) from a TXT file"""
        return TextLoader(str(file_path), encoding="utf-8").load()

    def load_from_pdf(self, file_path: Union[str, Path]) -> List[Document]:
        """Load document(s) from a single PDF file"""
        return PyPDFLoader(str(file_path)).load()

    def load_documents(self, sources: List[str]) -> List[Document]:
        """Load documents from URLs, PDF directories, PDF files, or TXT files"""
        docs: List[Document] = []
        for src in sources:
            if src.startswith(("http://", "https://")):
                docs.extend(self.load_from_url(src))
                continue

            path = Path(src)
            if path.is_dir():
                docs.extend(self.load_from_pdf_dir(path))
            elif path.suffix.lower() == ".pdf":
                docs.extend(self.load_from_pdf(path))
            elif path.suffix.lower() == ".txt":
                docs.extend(self.load_from_txt(path))
            else:
                raise ValueError(
                    f"Unsupported source type: {src}. "
                    "Use URL, .pdf, .txt file, or a folder of PDFs."
                )
        return docs

    # ---------- cleaning ----------

    @staticmethod
    def _clean(text: str) -> str:
        """Remove page headers, dotted form lines and lone page numbers (amendment marks are kept)"""
        text = re.sub(r"[\u200b-\u200f\u2060\ufeff]", "", text)  # zero-width characters
        text = re.sub(r"www\.lawcommission\.gov\.np", "", text)
        text = re.sub(r"\.{4,}", " ", text)               # "........" form lines
        text = re.sub(r"(?m)^[ \t]*\d{1,4}[ \t]*$", "", text)  # lines with only a number
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _strip_marks(text: str) -> Tuple[str, bool]:
        """Remove amendment symbols; report whether any were present"""
        had = bool(_AMEND_RE.search(text))
        text = _FOOTNOTE_RE.sub("", text)
        text = _AMEND_RE.sub("", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"[ \t]+([,.;:])", r"\1", text)
        return text, had

    @classmethod
    def act_name(cls, source: str) -> str:
        """Readable Act name from a file path"""
        stem = Path(str(source)).stem
        low = stem.lower()
        for key, name in ACT_NAMES.items():
            if key in low:
                return name
        return re.sub(r"[_\s]+", " ", stem).strip()

    @staticmethod
    def _classify(title: str, body: str) -> str:
        """penalty, definition, administrative, procedure or general (title and stated sentences only)"""
        if re.match(r"\s*definition", title, re.I):
            return "definition"
        if _PENALTY_TITLE.search(title) or _PENALTY_BODY.search(body):
            return "penalty"
        if _ADMIN_TITLE.search(title):
            return "administrative"
        if _PROC_TITLE.search(title):
            return "procedure"
        return "general"

    # ---------- structure detection ----------

    @staticmethod
    def _join_pages(pages: List[Document]) -> Tuple[str, List[int], List[int]]:
        """Join cleaned pages into one text; return text, page start offsets, page labels"""
        parts, starts, labels, pos = [], [], [], 0
        for p in pages:
            body = DocumentProcessor._clean(p.page_content)
            starts.append(pos)
            labels.append(int(p.metadata.get("page", 0)) + 1)  # 1-based for people
            parts.append(body)
            pos += len(body) + 1
        return "\n".join(parts), starts, labels

    @staticmethod
    def _find_sections(text: str) -> List[Tuple[int, int, str, str]]:
        """
        Return (start, body_start, number, title) for real section headings.
        Numbers must grow roughly in order, which rejects list items like "1. foo:".
        """
        found, last = [], 0
        for m in _SECTION_RE.finditer(text):
            n = int(m.group(1))
            suffix = m.group(2)
            if suffix and not suffix.islower() and not suffix.isupper():
                continue
            ok = (n > last and n - last <= 8) if last else n <= 5
            if suffix and n == last:
                ok = True  # 12A directly after 12
            if not ok:
                continue
            title = re.sub(r"\s+", " ", m.group(3)).strip()
            title = _AMEND_RE.sub("", title).strip(" :-")
            found.append((m.start(), m.end(), f"{n}{suffix}", title))
            last = n
        return found

    # ---------- chunking ----------

    @staticmethod
    def _lead_context(body: str, start: int, piece: str) -> str:
        """
        For a continuation piece, the lead-in lines it sits under, e.g.
        "(1) The person ... shall be punished as follows:- | (d) Anyone who produces ... as follows:-".
        Looks backwards from `start` for the last "(1)" and the last "(d)" line.
        """
        before = body[:start]
        parts = []
        for pat in (r"(?m)^[ \t]*\((\d{1,3})\)[^\n]*(?:\n(?![ \t]*\()[^\n]*){0,2}",
                    r"(?m)^[ \t]*\(([a-zA-Z]{1,3})\)[^\n]*(?:\n(?![ \t]*\()[^\n]*){0,2}"):
            found = list(re.finditer(pat, before))
            if not found:
                continue
            m = found[-1]
            first = re.match(r"\s*\(", piece)
            same_kind = first and re.match(pat.split("[^")[0].replace("(?m)^[ \\t]*", r"\s*"), piece)
            if same_kind:  # piece starts with this kind of marker itself
                continue
            text = re.sub(r"\s+", " ", m.group(0)).strip()
            if len(text) > 170:
                text = text[:170].rsplit(" ", 1)[0] + " ..."
            parts.append(text)
        return " | ".join(parts)

    def _make_chunks(
        self, act: str, source: str, body: str, number: Optional[str], title: str,
        chapter: str, pages: Tuple[int, int], amended: bool,
    ) -> List[Document]:
        body = body.strip()
        if len(body) < self.MIN_CHARS:
            return []
        unit = "Article" if "constitution" in act.lower() else "Section"
        label = f"{unit} {number}" if number else "Preamble"
        if len(body) <= int(self.chunk_size * 1.3):
            raw_pieces = [(body, 0)]
        else:
            raw_pieces = [(d.page_content.strip(), d.metadata.get("start_index", 0))
                          for d in self.splitter.create_documents([body])]
        raw_pieces = [(p, st) for p, st in raw_pieces if len(p) >= self.MIN_CHARS]
        pieces = [p for p, _ in raw_pieces]

        ctype = self._classify(title, body)  # whole section, so all its pieces share one type
        chunks: List[Document] = []
        for i, (piece, start) in enumerate(raw_pieces):
            cont = " (continued)" if i > 0 else ""
            context = self._lead_context(body, start, piece) if i > 0 else ""
            header = f"{act}, {label}{cont}" + (f": {title}" if title else "")
            subs = _SUBSECTION_RE.findall(piece)
            chunks.append(Document(
                page_content=f"{header}\n" + (f"[Context: {context}]\n" if context else "") + piece,
                metadata={
                    "source": source,
                    "act": act,
                    "chapter": chapter,
                    "section_no": number or "",
                    "section_title": title,
                    "page": pages[0] - 1,  # 0-based, as PyPDFLoader does
                    "page_start": pages[0],
                    "page_end": pages[1],
                    "part": i + 1,
                    "parts": len(pieces),
                    "subsections": f"({subs[0]})-({subs[-1]})" if subs else "",
                    "chunk_type": ctype,
                    "amended": amended,
                },
            ))
        return chunks

    def _split_file(self, source: str, pages: List[Document]) -> List[Document]:
        act = self.act_name(source)
        text, starts, labels = self._join_pages(pages)

        def page_at(pos: int) -> int:
            return labels[max(bisect.bisect_right(starts, pos) - 1, 0)]

        sections = self._find_sections(text)
        chapters = [(m.start(), f"Chapter {m.group(1)}: {m.group(2).strip()}")
                    for m in _CHAPTER_RE.finditer(text)]
        chap_pos = [c[0] for c in chapters]

        def chapter_at(pos: int) -> str:
            i = bisect.bisect_right(chap_pos, pos) - 1
            return chapters[i][1] if i >= 0 else ""

        chunks: List[Document] = []
        if len(sections) < 3:  # no statute structure found (txt / web page): plain splitting
            clean, had = self._strip_marks(text)
            return self._make_chunks(act, source, clean, None, "", "",
                                     (labels[0], labels[-1]), had)

        bounds = [(0, sections[0][0], None, "")] + [
            (s[1], sections[i + 1][0] if i + 1 < len(sections) else len(text), s[2], s[3])
            for i, s in enumerate(sections)
        ]
        for start, end, number, title in bounds:
            raw = text[start:end]
            # chapter headings sit at the end of the previous section; cut them off
            cm = _CHAPTER_RE.search(raw)
            if cm and number is not None:
                raw = raw[:cm.start()]
            body, had = self._strip_marks(raw)
            chunks.extend(self._make_chunks(
                act, source, body, number, title, chapter_at(start),
                (page_at(start), page_at(max(start, end - 1))), had,
            ))
        return chunks

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Group pages by file, then chunk each file by section; drop duplicates"""
        by_file: Dict[str, List[Document]] = {}
        for d in documents:
            by_file.setdefault(str(d.metadata.get("source", "")), []).append(d)

        seen, out = set(), []
        for source, pages in by_file.items():
            pages.sort(key=lambda d: d.metadata.get("page", 0))
            for chunk in self._split_file(source, pages):
                if chunk.page_content in seen:
                    continue
                seen.add(chunk.page_content)
                out.append(chunk)
        return out

    def process_urls(self, urls: List[str]) -> List[Document]:
        """Complete pipeline: load sources, then split into chunks"""
        return self.split_documents(self.load_documents(urls))

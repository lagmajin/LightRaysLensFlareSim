"""Keep the published gallery small and the research notes navigable."""
import re
import unittest
from pathlib import Path
from urllib.parse import unquote, urlsplit


class PublishedMedia(unittest.TestCase):
    def test_local_links_and_gallery(self):
        root=Path(__file__).resolve().parent
        linked=set()
        for doc in [root/'README.md',*(root/'docs').rglob('*.md')]:
            for url in re.findall(r'\]\(([^)\s]+)',doc.read_text(encoding='utf-8')):
                parts=urlsplit(url)
                if parts.scheme or parts.netloc or not parts.path:
                    continue
                path=(doc.parent/unquote(parts.path)).resolve()
                self.assertTrue(path.exists(),f'{doc.name} points to missing {url}')
                linked.add(path)
        for path in (root/'examples').rglob('*'):
            if path.suffix.lower() in {'.jpg','.png','.jpeg','.mp4','.mov','.webm','.gif','.webp'}:
                self.assertIn(path,linked,f'Document the current purpose or remove {path.name}')

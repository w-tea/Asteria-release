"""Render catalogue descriptions as text, retaining paragraph breaks and prompt notation."""
from html.parser import HTMLParser


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in ('style', 'script'):
            self.hidden += 1
        if tag in ('p', 'li', 'br', 'div'):
            self.parts.append('\n')
        if tag.startswith('lora:') and not self.hidden:
            self.parts.append(self.get_starttag_text())

    def handle_endtag(self, tag):
        if tag in ('style', 'script'):
            self.hidden = max(0, self.hidden - 1)
        if tag in ('p', 'li', 'div'):
            self.parts.append('\n')

    def handle_data(self, text):
        if not self.hidden:
            self.parts.append(text)


def plain(html):
    parser = _Text()
    parser.feed(html or '')
    parser.close()
    return '\n'.join(line.strip() for line in ''.join(parser.parts).splitlines() if line.strip())

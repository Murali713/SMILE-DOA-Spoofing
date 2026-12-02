"""Count the words of the manuscript abstract (math and macros count as one word each)."""
import re
from paths import TEX
m = open(f'{TEX}/main.tex').read()
a = m[m.index('\\begin{abstract}') + 16:m.index('\\end{abstract}')]
t = re.sub(r'\$[^$]*\$', 'X', a)
t = re.sub(r'\\[a-zA-Z]+', 'X', t)
print(len(t.split()))

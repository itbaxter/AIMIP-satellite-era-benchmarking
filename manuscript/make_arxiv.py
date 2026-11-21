"""Convert the AGU/JAMES main.tex into an arXiv preprint.

Styling follows the grl_land_budget preprint
(mac:/Users/ianbaxter/Documents/itb-pkgs/ACE2-ERA5/sae_v2/grl_land_budget/grl_land_budget.tex):
kourgeorge arxiv.sty, apacite author-year citations, coloured hyperref links, small bold captions,
[H] floats with tightened spacing, and the order abstract, keywords, Plain Language Summary, Key Points.
Line numbers are off for the public preprint; set LINENO = True to switch them on.

Usage: python3 make_arxiv.py <overleaf source dir> <build dir>
"""
import re
import sys
import pathlib

LINENO = False

src, out = map(pathlib.Path, sys.argv[1:3])
t = (src / "main.tex").read_text()

# Strip comments, because arXiv publishes the source. Escaped \% is kept.
t = "\n".join("" if l.lstrip().startswith("%") else re.sub(r"(?<!\\)%.*$", "%", l)
              for l in t.splitlines())
t = re.sub(r"\n{3,}", "\n\n", t)

title = re.search(r"\\title\{(.*?)\}\s*\n", t, re.S).group(1).strip()
kp = re.search(r"\\begin\{keypoints\}(.*?)\\end\{keypoints\}", t, re.S).group(1).strip()
body = t[t.index(r"\begin{abstract}"):t.index(r"\end{document}")]

# natbib-style citations (apacite natbibapa), as in grl_land_budget; apacite's own \cite
# clashes with hyperref.
body = re.sub(r"\\cite<([^>]*)>\{", lambda m: "\\citep[" + m.group(1) + "][]{", body)
body = re.sub(r"\\citeA\{", r"\\citet{", body)
body = re.sub(r"\\citeNP\{", r"\\citealp{", body)
body = re.sub(r"\\citeyearNP\{", r"\\citeyear{", body)
# hyperref reads a bare # in a \url nested inside \mbox as a macro parameter; escape it for this build only.
body = re.sub(r"(\\mbox\{\\url\{[^}]*?)(?<!\\)#", r"\1\\#", body)
body = re.sub(r"\\cite\{", r"\\citep{", body)
# apacite citations inside a caption are fragile under the article class.
body = "\n".join(re.sub(r"(?<!\\protect)\\cite", r"\\protect\\cite", l) if "\\caption{" in l else l
                 for l in body.splitlines())
# Most figures here are near full page, so [H] (used in grl_land_budget) leaves blank pages; let them float.
body = body.replace(r"\begin{figure}", r"\begin{figure}[tbp]")
body = body.replace(r"\acknowledgments", r"\section*{Acknowledgments}")
body = body.replace(r"\bibliography{main}", "\\bibliographystyle{apacite}\n\\bibliography{main}")

keywords = (r"\keywords{AI climate emulator \and AIMIP \and AMIP \and satellite-era trends"
            r" \and atmospheric circulation \and jet shift \and quasi-biennial oscillation"
            r" \and physical consistency}")
keypoints = ("\\section*{Key Points}\n\\begin{itemize}[leftmargin=1.4em,itemsep=1pt,label=$\\bullet$]\n"
             + kp + "\n\\end{itemize}\n")
body = body.replace(r"\end{abstract}", "\\end{abstract}\n\n" + keywords + "\n", 1)
# Key Points follow the Plain Language Summary, as in grl_land_budget.
i = body.index(r"\section{Introduction}")
body = body[:i] + keypoints + "\n" + body[i:]

# AGU's class makes every citation short ("et al." from the first use). apacite marks a key as already
# cited by defining \flag@<key>; predefining it for every cited key gives the same result under natbibapa.
keys = sorted({k.strip() for g in re.findall(r"\\cite[a-z]*(?:\[[^\]]*\]){0,2}\{([^}]*)\}", body)
               for k in g.split(",")})
shortcites = ("\\makeatletter\n" + "\n".join(f"\\@namedef{{flag@{k}}}{{DUMMY}}" for k in keys)
              + "\n\\makeatother\n")

pre = r"""\pdfoutput=1
\documentclass{article}
\usepackage{arxiv}

\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{amsmath,amssymb}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{float}
\usepackage{url}
\usepackage{xurl}
\usepackage{soul}
\raggedbottom
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}
\setlength{\floatsep}{7pt plus 2pt minus 2pt}
\setlength{\intextsep}{8pt plus 2pt minus 2pt}
\setlength{\abovecaptionskip}{5pt}
\setlength{\belowcaptionskip}{2pt}
\usepackage[font=small,labelfont=bf]{caption}
\captionsetup{singlelinecheck=false}

\usepackage[natbibapa]{apacite}
\usepackage[colorlinks=true,linkcolor=blue!45!black,citecolor=blue!45!black,
            urlcolor=blue!45!black]{hyperref}
SHORTCITES
LINENO

\title{TITLE}

\author{I.~Baxter$^{1}$, K.~Rucker$^{1}$, B.~Wu$^{2}$, P.~Hassanzadeh$^{1}$, T.~A.~Shaw$^{1}$ \\
  $^{1}$Department of the Geophysical Sciences, University of Chicago, Chicago, Illinois, USA \\
  $^{2}$School of Atmospheric Sciences, Nanjing University, Jiangsu, China \\
  \texttt{itbaxter@uchicago.edu}}

\renewcommand{\headeright}{Preprint}
\renewcommand{\undertitle}{}
\renewcommand{\shorttitle}{Benchmarking AIMIP models over the satellite era}

\begin{document}
\maketitle

""".replace("TITLE", title).replace("SHORTCITES", shortcites).replace(
    "LINENO", "\\usepackage[mathlines]{lineno}\n\\linenumbers" if LINENO else "")

(out / "main.tex").write_text(pre + body + "\\end{document}\n")

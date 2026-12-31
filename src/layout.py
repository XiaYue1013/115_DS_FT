"""Create Traditional Chinese Word/PPT submissions from measured results, never invented scores."""
from __future__ import annotations
import json
from pathlib import Path
import textwrap
import pandas as pd
from PIL import Image
from docx import Document
from docx.shared import Inches as DI, Pt as DP, RGBColor as DC
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pptx import Presentation
from pptx.util import Inches as PI, Pt as PP
from pptx.dml.color import RGBColor as PC
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR

ROOT=Path(__file__).resolve().parents[1]
DEL=ROOT/'deliverables'; FIG=ROOT/'outputs'/'figures'; TAB=ROOT/'outputs'/'tables'
FONT='Droid Sans Fallback'
INK='182B40'; TEAL='008D86'; BLUE='4876B8'; ORANGE='E69A3A'; PAPER='F5F4EE'; GRAY='536678'; WHITE='FFFFFF'


class Report:
    def __init__(self):
        self.doc=Document(); self.md=[]
        sec=self.doc.sections[0]
        sec.page_width=DI(8.27);sec.page_height=DI(11.69)
        sec.top_margin=DI(.62);sec.bottom_margin=DI(.62);sec.left_margin=DI(.72);sec.right_margin=DI(.72)
        sec.header_distance=DI(.25);sec.footer_distance=DI(.25)
        for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Caption']:
            style=self.doc.styles[name];style.font.name='Arial'
            style._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),FONT)
            style.font.color.rgb=DC.from_string(INK)
        style=self.doc.styles['Normal'];style.font.size=DP(10.5)
        style.paragraph_format.line_spacing=1.20
        style.paragraph_format.space_after=DP(6)
        for name,size in [('Title',32),('Heading 1',20),('Heading 2',13),('Heading 3',11)]:
            self.doc.styles[name].font.size=DP(size)
            self.doc.styles[name].font.color.rgb=DC.from_string(TEAL if name!='Title' else INK)
        self.doc.styles['Caption'].font.size=DP(9)
        head=sec.header.paragraphs[0];head.text='MACHINE LEARNING  /  期末專題';head.style='Caption'
        foot=sec.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.RIGHT
        foot.add_run('規格 × 定價 × 市場定位   |   ')
        field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');foot._p.append(field)
        self.doc.core_properties.title='科技產品規格與定價關係預測：筆電與手機'
        self.doc.core_properties.subject='規格字串解析、特徵縮放、迴歸、KNN、K-means、性價比殘差與市場定位'
        self.doc.core_properties.author=''

    def page(self,title):
        self.doc.add_page_break();self.doc.add_heading(title,1);self.md.append('\n# '+title+'\n')
    def p(self,text,style=None):
        p=self.doc.add_paragraph(text,style);self.md.append(text+'\n');return p
    def h(self,text): self.doc.add_heading(text,2);self.md.append('## '+text+'\n')
    def table(self,headers,rows,widths=None):
        t=self.doc.add_table(rows=1, cols=len(headers));t.style='Light Shading Accent 1'
        for c,h in zip(t.rows[0].cells,headers):c.text=str(h)
        for row in rows:
            for c,v in zip(t.add_row().cells,row):c.text=str(v)
        for i,row in enumerate(t.rows):
            trPr=row._tr.get_or_add_trPr(); no_split=OxmlElement('w:cantSplit');trPr.append(no_split)
            if i==0:
                repeat=OxmlElement('w:tblHeader');trPr.append(repeat)
            for j,cell in enumerate(row.cells):
                if widths: cell.width=DI(widths[j])
                for p in cell.paragraphs:
                    p.paragraph_format.space_after=DP(3);p.paragraph_format.space_before=DP(3);p.paragraph_format.line_spacing=1.05
                    for run in p.runs:
                        run.font.size=DP(9)
                        run.font.name='Arial'; run._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),FONT)
        self.md.append('| '+' | '.join(map(str,headers))+' |\n| '+' | '.join(['---']*len(headers))+' |\n')
        self.md.extend('| '+' | '.join(map(str,row))+' |\n' for row in rows)
        self.doc.add_paragraph().paragraph_format.space_after=DP(0)
    def pic(self,name,caption,width=6.3):
        self.doc.add_picture(str(FIG/(name+'.png')),width=DI(width))
        self.doc.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
        p=self.doc.add_paragraph(caption,'Caption');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        self.md.append(f'![{caption}](../outputs/figures/{name}.png)\n')
    def save(self):
        self.doc.save(DEL/'期末專題報告.docx')
        import re
        text=re.sub(r'\|\n\n(?=\|)','|\n','\n'.join(self.md))
        (DEL/'報告文字版.md').write_text(text,encoding='utf-8')


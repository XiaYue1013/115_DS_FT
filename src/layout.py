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

class Deck:
    def __init__(self):
        self.prs=Presentation();self.prs.slide_width=PI(13.333);self.prs.slide_height=PI(7.5)
        self.notes=[]
        self.prs.core_properties.title='科技產品規格與定價關係預測'
        self.prs.core_properties.author=''
    def rect(self,s,x,y,w,h,fill,line=None,radius=False):
        sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,PI(x),PI(y),PI(w),PI(h))
        sh.fill.solid();sh.fill.fore_color.rgb=PC.from_string(fill)
        sh.line.fill.background() if line is None else None
        if line:sh.line.color.rgb=PC.from_string(line)
        return sh
    def text(self,s,x,y,w,h,text,size=20,color=INK,bold=False):
        sh=s.shapes.add_textbox(PI(x),PI(y),PI(w),PI(h));tf=sh.text_frame;tf.word_wrap=True
        tf.margin_left=PI(.02);tf.margin_right=PI(.02);tf.margin_top=PI(.02);tf.margin_bottom=0
        for i,line in enumerate(text.split('\n')):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.space_after=PP(8)
            run=p.add_run();run.text=line;run.font.name='Arial';run.font.size=PP(size);run.font.bold=bold;run.font.color.rgb=PC.from_string(color)
            from lxml import etree
            ea=etree.SubElement(run._r.get_or_add_rPr(),'{http://schemas.openxmlformats.org/drawingml/2006/main}ea');ea.set('typeface',FONT)
        return sh
    def slide(self,title,section,note,dark=False):
        s=self.prs.slides.add_slide(self.prs.slide_layouts[6]);bg=s.background.fill;bg.solid();bg.fore_color.rgb=PC.from_string(INK if dark else PAPER)
        if not dark:
            self.rect(s,.5,.42,.08,.28,TEAL)
            self.text(s,.75,.36,11.6,.4,section.upper(),11,TEAL,True)
            self.text(s,.7,.94,11.95,.85,title,29,INK,True)
            self.rect(s,.72,6.95,11.9,.012,'D5DCD9')
            self.text(s,.72,7.08,10.5,.22,'ML FINAL PROJECT   /   筆電 × 手機｜規格與定價',8,GRAY)
        self.text(s,12.0,7.02,.58,.3,f'{len(self.prs.slides):02d}',10,WHITE if dark else GRAY)
        s.notes_slide.notes_text_frame.text=note
        self.notes.append((len(self.prs.slides),title,note))
        return s
    def pic(self,s,name,x,y,w,h):
        path=FIG/(name+'.png');im=Image.open(path);iw,ih=im.size
        scale=min(w/iw,h/ih);nw,nh=iw*scale,ih*scale
        self.rect(s,x,y,w,h,WHITE)
        s.shapes.add_picture(str(path),PI(x+(w-nw)/2),PI(y+(h-nh)/2),width=PI(nw),height=PI(nh))
    def card(self,s,x,y,w,num,label,accent=TEAL):
        self.rect(s,x,y,w,1.15,WHITE,radius=True)
        self.text(s,x+.18,y+.12,w-.36,.5,num,29,accent,True)
        self.text(s,x+.18,y+.72,w-.36,.3,label,11,GRAY)
    def bullets(self,s,x,y,w,items,size=19,gap=1.05):
        for i,(title,body) in enumerate(items):
            yy=y+i*gap
            self.rect(s,x,yy+.06,.07,.22,TEAL)
            self.text(s,x+.22,yy,w-.22,.4,title,size,INK,True)
            self.text(s,x+.22,yy+.43,w-.22,gap-.45,body,size-4,GRAY)
    def table(self,s,x,y,width,headers,rows,col_widths=None,row_h=.52,size=14):
        shape=s.shapes.add_table(len(rows)+1,len(headers),PI(x),PI(y),PI(width),PI(row_h*(len(rows)+1)))
        t=shape.table
        if col_widths:
            for col,w in zip(t.columns,col_widths):col.width=PI(w)
        for i,row in enumerate([headers]+rows):
            for j,v in enumerate(row):
                c=t.cell(i,j);c.text=str(v);c.margin_left=PI(.12);c.margin_right=PI(.09);c.margin_top=PI(.07);c.margin_bottom=PI(.04)
                c.fill.solid();c.fill.fore_color.rgb=PC.from_string(INK if i==0 else (WHITE if i%2 else 'E9EEEB'))
                c.vertical_anchor=MSO_ANCHOR.MIDDLE
                for p in c.text_frame.paragraphs:
                    for run in p.runs:
                        run.font.name='Arial';run.font.size=PP(size);run.font.bold=i==0;run.font.color.rgb=PC.from_string(WHITE if i==0 else INK)
                        from lxml import etree
                        ea=etree.SubElement(run._r.get_or_add_rPr(),'{http://schemas.openxmlformats.org/drawingml/2006/main}ea');ea.set('typeface',FONT)
        return shape
    def save(self,name='期末專題簡報.pptx',notes_name='簡報講稿.md',heading='科技產品規格與定價關係預測｜逐頁講稿',timing='建議時間：20–25 分鐘。圖中指標來自 outputs/results.json。'):
        self.prs.save(DEL/name)
        text=[f'# {heading}',timing+'\n']
        for i,title,note in self.notes:text.append(f'## {i:02d}｜{title}\n\n{note}\n')
        (DEL/notes_name).write_text('\n'.join(text),encoding='utf-8')

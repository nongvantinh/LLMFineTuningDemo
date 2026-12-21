from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
D=Document(); sec=D.sections[0]; sec.page_width=Inches(8.5); sec.page_height=Inches(11); sec.top_margin=Inches(.76); sec.bottom_margin=Inches(.75); sec.left_margin=Inches(.8); sec.right_margin=Inches(.8)
styles=D.styles
for name in ['Normal','Heading 1','Heading 2','Title','Subtitle']:
    styles[name].font.name='Calibri'
styles['Normal'].font.size=Pt(11); styles['Normal'].paragraph_format.space_after=Pt(7); styles['Normal'].paragraph_format.line_spacing=1.12
for name,sz in [('Title',29),('Heading 1',20),('Heading 2',14)]:
    s=styles[name]; s.font.size=Pt(sz); s.font.bold=True; s.font.color.rgb=RGBColor.from_string('12283B'); s.paragraph_format.space_before=Pt(13); s.paragraph_format.space_after=Pt(6)
styles['Subtitle'].font.size=Pt(13); styles['Subtitle'].font.color.rgb=RGBColor.from_string('526878')
D.core_properties.title='Comparative LLM fine-tuning: interim report';D.core_properties.author='Nong Van Tinh and project collaborator'
def P(t,style=None):return D.add_paragraph(t,style)
def H(t):D.add_heading(t,2)
def T(headers,rows,widths):
    tab=D.add_table(rows=1, cols=len(headers));tab.alignment=WD_TABLE_ALIGNMENT.CENTER;tab.autofit=False
    for i,w in enumerate(widths):tab.columns[i].width=Inches(w)
    for i,txt in enumerate(headers):tab.rows[0].cells[i].text=txt
    for vals in rows:
        cells=tab.add_row().cells
        for i,v in enumerate(vals):cells[i].text=str(v)
    for ri,row in enumerate(tab.rows):
        for ci,cell in enumerate(row.cells):
            cell.width=Inches(widths[ci]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcPr=cell._tc.get_or_add_tcPr(); mar=OxmlElement('w:tcMar')
            for side in ('top','left','bottom','right'):
                e=OxmlElement('w:'+side);e.set(qn('w:w'),'90');e.set(qn('w:type'),'dxa');mar.append(e)
            tcPr.append(mar)
            if ri==0:
                sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'12283B');tcPr.append(sh)
            else:
                sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'F1F6F6' if 'Pending' not in cell.text else 'FFF2D7');tcPr.append(sh)
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1.06
                if ci>0:p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs:
                    r.font.size=Pt(10);r.bold=(ri==0 or ci==0);r.font.color.rgb=RGBColor.from_string('FFFFFF' if ri==0 else '1A3040')
    D.add_paragraph().paragraph_format.space_after=Pt(0)
    return tab
D.add_heading('Comparative LLM fine-tuning',0);P('QLoRA for constrained autonomous-agent decisions', 'Subtitle');P('Interim experimental report  |  21 December 2026  |  Two of four models complete')
H('Abstract');P('This study compares four instruction-tuned language model families using a shared parameter-efficient training pipeline and a reproducible synthetic decision dataset. Two models have completed all three experimental phases. On 100 held-out test examples, Qwen3-4B-Instruct-2507 improved from 47% to 98% exact decision accuracy, while Phi-4-mini-instruct improved from 0% to 97%. Both tuned models emitted valid JSON and schema on every test example. SmolLM3-3B and Granite-3.3-2B-Instruct remain pending; a final four-model ranking is not yet justified.')
H('Research question and task');P('Can compact adapters improve exact, machine-readable decisions under resource constraints? Each state specifies available energy, task priorities, costs and blocked flags. The deterministic oracle filters infeasible tasks, chooses the highest priority, breaks ties by lower cost and then lexical ID, and returns WAIT when no task is feasible.')
H('Model ownership and status');T(['Model','Size class','Owner','Status'],[['Qwen3-4B-Instruct-2507','4B','Student 1','Complete'],['Phi-4-mini-instruct','3.8B','Student 1','Complete'],['SmolLM3-3B','3B','Student 2','Pending'],['Granite-3.3-2B-Instruct','2B','Student 2','Pending']],[3.0,1.0,1.2,1.7])
H('Experimental protocol');P('The fixed dataset contains 600 training, 100 validation and 100 held-out test examples (seed 42). Smoke tests use five steps and ten validation examples; qualification uses 100 steps and all 100 validation examples. Final runs repeat the qualified configuration on the training split and evaluate only against the held-out test split. No parameter was selected from test outcomes.')
D.add_page_break();D.add_heading('Methodology and results',1)
H('Shared QLoRA configuration');P('The base is frozen and quantized using 4-bit NF4 with double quantization. LoRA rank 8, alpha 16 and dropout 0.05 target all linear modules. Maximum sequence length is 1,024; batch size 1, accumulation 8, learning rate 2e-4, seed 42. FP16 is used on the Tesla T4. Training masks prompt and padding tokens, retaining completion-only loss. The same greedy decoding and strict JSON/schema/oracle grading apply before and after training.')
H('All completed experimental phases');T(['Model','Smoke val/10','Validation/100','Final test/100'],[['Qwen','50% → 40%','38% → 93%','47% → 98%'],['Phi','0% → 30%','0% → 91%','0% → 97%'],['SmolLM','Pending','Pending','Pending'],['Granite','Pending','Pending','Pending']],[1.2,1.9,1.9,1.9])
H('Measured resource and quality comparison');T(['Metric','Qwen','Phi'],[['Exact test accuracy gain','+51 pp','+97 pp'],['JSON / schema after tuning','100% / 100%','100% / 100%'],['Fixed / regressed examples','53 / 2','97 / 0'],['Training duration','828.7 s','579.5 s'],['Peak allocated GPU memory','4.64 GiB','5.72 GiB'],['Mean / last logged loss','0.0396 / 0.0040','0.0582 / 0.0134'],['Mean inference seconds (base → tuned)','2.11 → 2.98','2.47 → 1.49'],['Trainable parameters','16,515,072','11,534,336'],['Adapter size (decimal MB)','66.13 MB','46.17 MB']],[3.3,1.8,1.8])
P('Interpretation: Phi baseline output was not valid JSON under the shared protocol. Its large strict-accuracy gain combines format acquisition and correct decisions. Qwen already produced valid JSON, making its gain a more direct decision-accuracy comparison. Qwen’s unfavorable smoke result is retained.')
D.add_page_break();D.add_heading('Verification and remaining work',1)
H('Evidence and reproducibility');P('Both completed full runs saved adapters and reloaded them onto fresh quantized base models before evaluation. The CPU-only compare.py audit regraded all 400 saved predictions, checked exact ordered test IDs and oracle targets, validated model revisions and source hashes, and recomputed binary adapter and manifest SHA-256. The computed hashes match the measured run records.')
H('Limitations');P('The dataset is synthetic and narrowly rule-based. Results do not establish general reasoning or gameplay competence. Only one seed and training configuration were measured. Inference time is sensitive to generated token length, runtime load and device/software configuration; peak allocated GPU memory is not whole-device utilization. A one-point difference between the two tuned models is not sufficient to claim overall superiority.')
H('Classmate handoff');P('For each of SmolLM3 and Granite, import the prepared smoke, validation and final notebooks into a private Kaggle account with T4 and Internet enabled. Run each phase in a fresh execution, retain the configuration, report failures and negative results, and provide the full runs directories with manifests, raw predictions, metrics, training logs, adapters, tokenizer and checkpoints. Include exact notebook version and source commit. Share artifacts privately; do not commit large weights or credentials to the public repository.')
H('Final deliverables');P('After both remaining models are available, rerun compare.py on all four final run directories, update the 44-slide interim presentation and this report with actual measurements, and prepare the interactive adapter demonstration. The current presentation deliberately reserves pending result panels instead of inventing data.')
H('References and source');P('Hu et al. (2021), LoRA: Low-Rank Adaptation of Large Language Models. arxiv.org/abs/2106.09685');P('Dettmers et al. (2023), QLoRA: Efficient Finetuning of Quantized LLMs. arxiv.org/abs/2305.14314');P('Project: github.com/nongvantinh/LLMFineTuningDemo. See docs/measured-results.md, docs/comparison.md, results/comparison.json and configs/models.json for experiment provenance and pinned model cards.')
# Remove the template's decorative title border.
title_ppr=D.styles['Title']._element.find(qn('w:pPr'))
for border in title_ppr.findall(qn('w:pBdr')):
    title_ppr.remove(border)
D.save('docs/deliverables/LLM_Fine_Tuning_Comparison_Report_Interim.docx')

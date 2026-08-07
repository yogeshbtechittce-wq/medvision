import os
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

def generate_clinical_pdf(
    report_id: str,
    original_image_path: str,
    heatmap_image_path: str,
    modality: str,
    disease: str,
    confidence: float,
    severity: str,
    findings: dict,
    evidence: dict,
    recommendations: list,
    output_pdf_path: str
) -> str:
    """
    Generates a premium, medical-grade clinical PDF report.
    Returns the path to the generated PDF.
    """
    try:
        # Document Setup
        doc = SimpleDocTemplate(
            output_pdf_path,
            pagesize=letter,
            rightMargin=0.5 * inch,
            leftMargin=0.5 * inch,
            topMargin=0.5 * inch,
            bottomMargin=0.5 * inch
        )
        
        styles = getSampleStyleSheet()
        
        # Custom styles
        title_style = ParagraphStyle(
            name='TitleStyle',
            fontName='Helvetica-Bold',
            fontSize=22,
            leading=26,
            textColor=colors.HexColor('#0f172a'), # slate-900
            alignment=0 # Left
        )
        
        subtitle_style = ParagraphStyle(
            name='SubtitleStyle',
            fontName='Helvetica',
            fontSize=10,
            leading=14,
            textColor=colors.HexColor('#64748b'), # slate-500
        )
        
        section_heading = ParagraphStyle(
            name='SectionHeading',
            fontName='Helvetica-Bold',
            fontSize=14,
            leading=18,
            textColor=colors.HexColor('#0f172a'),
            spaceBefore=12,
            spaceAfter=6
        )

        body_style = ParagraphStyle(
            name='BodyStyle',
            fontName='Helvetica',
            fontSize=10,
            leading=14,
            textColor=colors.HexColor('#334155'), # slate-700
        )
        
        bullet_style = ParagraphStyle(
            name='BulletStyle',
            fontName='Helvetica',
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor('#334155'),
            leftIndent=15,
            firstLineIndent=-10,
            spaceAfter=4
        )

        meta_label_style = ParagraphStyle(
            name='MetaLabel',
            fontName='Helvetica-Bold',
            fontSize=9,
            leading=12,
            textColor=colors.HexColor('#475569')
        )
        
        meta_val_style = ParagraphStyle(
            name='MetaValue',
            fontName='Helvetica',
            fontSize=9,
            leading=12,
            textColor=colors.HexColor('#0f172a')
        )

        disclaimer_style = ParagraphStyle(
            name='DisclaimerStyle',
            fontName='Helvetica-Oblique',
            fontSize=8,
            leading=11,
            textColor=colors.HexColor('#94a3b8'), # slate-400
            alignment=1 # Centered
        )

        story = []
        
        # 1. Header Section
        story.append(Paragraph("MEDVISION AI CLINICAL ENGINE", title_style))
        story.append(Paragraph("Automated Educational & Research Decision Support Report", subtitle_style))
        story.append(Spacer(1, 10))
        
        # Colored status bar (Neon blue/green accent)
        severity_colors = {
            "Normal": "#10b981", # Emerald
            "Mild": "#3b82f6", # Blue
            "Moderate": "#f59e0b", # Amber
            "Severe": "#ef4444" # Red
        }
        accent_color = severity_colors.get(severity, "#10b981")
        
        story.append(HRFlowable(
            width="100%", 
            thickness=4, 
            color=colors.HexColor(accent_color), 
            spaceAfter=15
        ))
        
        # 2. Report Metadata Grid
        date_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
        meta_data = [
            [
                Paragraph("Report ID:", meta_label_style), Paragraph(report_id, meta_val_style),
                Paragraph("Scan Type:", meta_label_style), Paragraph(modality, meta_val_style)
            ],
            [
                Paragraph("Created Date:", meta_label_style), Paragraph(date_str, meta_val_style),
                Paragraph("Status:", meta_label_style), Paragraph("Completed", meta_val_style)
            ],
            [
                Paragraph("AI Primary Diagnosis:", meta_label_style), Paragraph(f"<b>{disease}</b>", meta_val_style),
                Paragraph("Confidence Score:", meta_label_style), Paragraph(f"<b>{confidence * 100:.1f}%</b>", meta_val_style)
            ],
            [
                Paragraph("Clinical Severity:", meta_label_style), Paragraph(f"<font color='{accent_color}'><b>{severity}</b></font>", meta_val_style),
                Paragraph("Analysis Pipeline:", meta_label_style), Paragraph("ConvNeXt + Seg-Net", meta_val_style)
            ]
        ]
        
        meta_table = Table(meta_data, colWidths=[1.5*inch, 2.0*inch, 1.5*inch, 2.0*inch])
        meta_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f8fafc')),
            ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#e2e8f0')),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#f1f5f9')),
            ('TOPPADDING', (0,0), (-1,-1), 6),
            ('BOTTOMPADDING', (0,0), (-1,-1), 6),
            ('LEFTPADDING', (0,0), (-1,-1), 8),
            ('RIGHTPADDING', (0,0), (-1,-1), 8),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ]))
        story.append(meta_table)
        story.append(Spacer(1, 15))
        
        # 3. Medical Images (Original and Heatmap Side-by-Side)
        image_data = []
        col_widths = [3.4*inch, 3.4*inch]
        
        # We need to resize images to fit report cleanly
        # Safe image extraction and scaling
        orig_img_flow = None
        heat_img_flow = None
        
        if os.path.exists(original_image_path):
            try:
                orig_img_flow = Image(original_image_path, width=3.2*inch, height=3.2*inch)
            except Exception:
                orig_img_flow = Paragraph("Original Image loading error", body_style)
        else:
            orig_img_flow = Paragraph("Original Image Not Available", body_style)

        if os.path.exists(heatmap_image_path):
            try:
                heat_img_flow = Image(heatmap_image_path, width=3.2*inch, height=3.2*inch)
            except Exception:
                heat_img_flow = Paragraph("Heatmap Image loading error", body_style)
        else:
            heat_img_flow = Paragraph("GradCAM Heatmap Not Available", body_style)

        image_data = [
            [Paragraph("<b>Original Input Scan</b>", meta_label_style), Paragraph("<b>AI GradCAM Explainability Heatmap</b>", meta_label_style)],
            [orig_img_flow, heat_img_flow]
        ]
        
        image_table = Table(image_data, colWidths=col_widths)
        image_table.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('BOTTOMPADDING', (0,0), (-1,0), 4),
            ('TOPPADDING', (0,0), (-1,-1), 4),
            ('BOX', (0,1), (0,1), 1, colors.HexColor('#e2e8f0')),
            ('BOX', (1,1), (1,1), 1, colors.HexColor('#e2e8f0')),
        ]))
        story.append(image_table)
        story.append(Spacer(1, 15))
        
        # 4. Clinical Findings Section
        story.append(Paragraph("Clinical Findings & Observations", section_heading))
        summary_text = findings.get("summary", "Findings summary not available.")
        story.append(Paragraph(summary_text, body_style))
        story.append(Spacer(1, 8))
        
        # Add granular findings if present
        detailed_findings = findings.get("details", [])
        for f in detailed_findings:
            story.append(Paragraph(f"&bull; {f}", bullet_style))
            
        story.append(Spacer(1, 10))
        
        # 5. Scientific Evidence / Medical Knowledge Base
        story.append(Paragraph("Evidence-Based Reference Context", section_heading))
        evidence_list = evidence.get("evidence", [])
        if evidence_list:
            for ev in evidence_list:
                ref_text = f"<b>{ev.get('source', 'Medical Source')}</b>: {ev.get('text', '')}"
                story.append(Paragraph(f"&bull; {ref_text}", bullet_style))
        else:
            story.append(Paragraph("No academic reference matches available in the local knowledge index.", body_style))
            
        story.append(Spacer(1, 10))
        
        # 6. Recommendations
        story.append(Paragraph("Clinical Action & Recommendations", section_heading))
        recs = recommendations
        if recs:
            for r in recs:
                story.append(Paragraph(f"&bull; {r}", bullet_style))
        else:
            story.append(Paragraph("Routine clinical follow-up as per standard institutional protocols.", body_style))
            
        story.append(Spacer(1, 20))
        
        # 7. Regulatory Disclaimer (Mandatory)
        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#cbd5e1'), spaceAfter=8))
        disclaimer_text = (
            "<b>REGULATORY DISCLAIMER:</b> This document is generated automatically by an artificial intelligence "
            "decision-support system. It is designed for educational, research, and training purposes ONLY. "
            "This report does not constitute a guaranteed medical diagnosis or advice. All clinical decisions, "
            "treatment plans, and diagnostics must be reviewed and authorized by a licensed healthcare professional."
        )
        story.append(Paragraph(disclaimer_text, disclaimer_style))
        
        # Build Document
        doc.build(story)
        return output_pdf_path
        
    except Exception as e:
        print(f"Error generating PDF: {str(e)}")
        # Raise exception to handle in callers
        raise e

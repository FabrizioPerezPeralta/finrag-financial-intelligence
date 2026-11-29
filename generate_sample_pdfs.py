import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

OUTPUT_DIR = "sample_reports"
os.makedirs(OUTPUT_DIR, exist_ok=True)

styles = getSampleStyleSheet()

# Estilos personalizados
title_style = ParagraphStyle(
    'DocTitle',
    parent=styles['Heading1'],
    fontName='Helvetica-Bold',
    fontSize=22,
    leading=26,
    textColor=colors.HexColor('#0f172a'),
    spaceAfter=12
)

subtitle_style = ParagraphStyle(
    'DocSubTitle',
    parent=styles['Heading2'],
    fontName='Helvetica',
    fontSize=13,
    leading=16,
    textColor=colors.HexColor('#3b82f6'),
    spaceAfter=20
)

h2_style = ParagraphStyle(
    'Heading2Custom',
    parent=styles['Heading2'],
    fontName='Helvetica-Bold',
    fontSize=14,
    leading=18,
    textColor=colors.HexColor('#1e293b'),
    spaceBefore=14,
    spaceAfter=8
)

body_style = ParagraphStyle(
    'BodyCustom',
    parent=styles['Normal'],
    fontName='Helvetica',
    fontSize=10,
    leading=14,
    textColor=colors.HexColor('#334155'),
    spaceAfter=8
)

# ----------------- REPORTE 1: TECHCORP 10-K ANNUAL REPORT -----------------
def generate_techcorp_pdf():
    pdf_path = os.path.join(OUTPUT_DIR, "TechCorp_Annual_Report_2025.pdf")
    doc = SimpleDocTemplate(pdf_path, pagesize=letter, rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54)
    story = []

    # Página 1: Portada y Resumen Ejecutivo
    story.append(Paragraph("TechCorp Global Solutions Inc.", title_style))
    story.append(Paragraph("Form 10-K: Annual Report for the Fiscal Year Ended December 31, 2025", subtitle_style))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Item 1. Executive Summary & Financial Highlights", h2_style))
    story.append(Paragraph(
        "During fiscal year 2025, TechCorp delivered record financial performance driven by enterprise cloud adoption and AI infrastructure demand. "
        "Total revenue reached <b>$48,500 million</b>, representing a <b>18.4% year-over-year increase</b> compared to $40,960 million in fiscal year 2024.",
        body_style
    ))
    story.append(Paragraph(
        "Operating income expanded by 24.1% to reach <b>$14,200 million</b>, with operating margin expanding 130 basis points to <b>29.3%</b>. "
        "Adjusted EBITDA totaled <b>$17,850 million</b>, supported by robust gross margins in cloud subscription services.",
        body_style
    ))
    story.append(Spacer(1, 12))

    # Tabla financiera
    table_data = [
        ["Financial Metric (in millions USD)", "FY 2024", "FY 2025", "YoY Change (%)"],
        ["Cloud Enterprise Revenue", "$22,400", "$28,900", "+29.0%"],
        ["Hardware & Devices Revenue", "$18,560", "$19,600", "+5.6%"],
        ["Total Revenue", "$40,960", "$48,500", "+18.4%"],
        ["Gross Profit (72.5% margin)", "$29,286", "$35,162", "+20.1%"],
        ["Operating Income (EBIT)", "$11,440", "$14,200", "+24.1%"],
        ["Adjusted EBITDA", "$14,600", "$17,850", "+22.3%"],
        ["Net Income", "$9,150", "$11,380", "+24.4%"],
        ["Diluted EPS ($)", "$3.12", "$3.89", "+24.7%"]
    ]
    t = Table(table_data, colWidths=[200, 90, 90, 100])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1e293b')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), 9),
        ('BOTTOMPADDING', (0,0), (-1,0), 7),
        ('ALIGN', (1,0), (-1,-1), 'RIGHT'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f8fafc')])
    ]))
    story.append(t)
    story.append(PageBreak())

    # Página 2: Flujo de Caja y Guidance
    story.append(Paragraph("Item 2. Cash Flow, Capital Expenditures & Future Guidance", h2_style))
    story.append(Paragraph(
        "Cash flows from operating activities reached <b>$16,400 million</b> in FY 2025 compared to $13,200 million in FY 2024. "
        "Capital expenditures (CapEx) totaled <b>$4,200 million</b>, primarily allocated toward expanding hyperscale datacenter capacity and custom silicon development. "
        "Consequently, Free Cash Flow (FCF) rose to <b>$12,200 million</b>, representing a 25.2% cash conversion rate relative to total revenue.",
        body_style
    ))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Guidance & Outlook for Fiscal Year 2026", h2_style))
    story.append(Paragraph(
        "For fiscal year 2026, management provides the following forward-looking guidance based on current market visibility:",
        body_style
    ))
    story.append(Paragraph("• <b>Revenue Guidance:</b> Expected between $55,000 million and $57,000 million (representing 13.4% to 17.5% annual growth).", body_style))
    story.append(Paragraph("• <b>Operating Margin:</b> Projected to sustain between 29.5% and 30.5%.", body_style))
    story.append(Paragraph("• <b>CapEx Spending:</b> Expected to scale to $5,000 million to satisfy enterprise demand for AI hosting infrastructure.", body_style))
    story.append(Paragraph("• <b>Share Repurchase Program:</b> Board authorized an additional $10,000 million share buyback authorization.", body_style))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Item 3. Disclosed Operational and Market Risk Factors", h2_style))
    story.append(Paragraph(
        "1. <i>Semiconductor Supply Chain Bottlenecks:</i> Dependence on single-source advanced packaging suppliers could limit datacenter buildout timelines.<br/>"
        "2. <i>Cybersecurity and Data Compliance:</i> Increasing regulatory scrutiny regarding cross-border data sovereignty (GDPR, EU AI Act) presents potential compliance costs of up to $350 million.<br/>"
        "3. <i>Foreign Exchange Volatility:</i> 42% of revenue is generated outside the United States; currency headwinds could impact operating margins by 50 to 90 basis points.",
        body_style
    ))

    doc.build(story)
    print(f"✅ Creado: {pdf_path}")

# ----------------- REPORTE 2: APEX RETAIL 10-Q EARNINGS CALL -----------------
def generate_retail_pdf():
    pdf_path = os.path.join(OUTPUT_DIR, "Apex_Retail_Q3_Earnings_Call.pdf")
    doc = SimpleDocTemplate(pdf_path, pagesize=letter, rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54)
    story = []

    # Página 1: Resumen de Resultados Trimestrales Q3
    story.append(Paragraph("Apex Retail Corporation", title_style))
    story.append(Paragraph("Q3 2025 Financial Results & Earnings Call Transcript", subtitle_style))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Management Remarks: CEO Opening Statement", h2_style))
    story.append(Paragraph(
        "Good morning and welcome to Apex Retail's third quarter 2025 earnings conference call. "
        "In Q3 2025, net sales increased <b>8.2% to $12,450 million</b>, compared to $11,510 million in the prior year period. "
        "Comparable store sales (same-store sales) grew <b>4.6%</b>, driven by strong grocery market share gains and omnichannel fulfillment growth.",
        body_style
    ))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Profitability and Margin Analysis", h2_style))
    story.append(Paragraph(
        "Gross profit margin was <b>26.4%</b>, contracting 40 basis points year-over-year due to elevated freight costs and targeted promotional pricing in discretionary categories. "
        "Operating income stood at <b>$890 million</b> compared to $845 million in Q3 2024. "
        "Adjusted EBITDA for the quarter was <b>$1,320 million</b>, yielding an adjusted EBITDA margin of <b>10.6%</b>.",
        body_style
    ))
    story.append(Spacer(1, 10))

    retail_table = [
        ["Quarterly Metric (Q3 2025)", "Q3 2024", "Q3 2025", "Growth / Change"],
        ["Net Sales", "$11,510 M", "$12,450 M", "+8.2%"],
        ["Same-Store Sales Growth", "+3.1%", "+4.6%", "+150 bps"],
        ["Gross Margin", "26.8%", "26.4%", "-40 bps"],
        ["Operating Income", "$845 M", "$890 M", "+5.3%"],
        ["Adjusted EBITDA", "$1,215 M", "$1,320 M", "+8.6%"],
        ["Digital / Omnichannel Sales", "$1,850 M", "$2,420 M", "+30.8%"]
    ]
    t_retail = Table(retail_table, colWidths=[200, 90, 90, 100])
    t_retail.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f766e')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), 9),
        ('ALIGN', (1,0), (-1,-1), 'RIGHT'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f0fdfa')])
    ]))
    story.append(t_retail)
    story.append(PageBreak())

    # Página 2: Q&A con Analistas de Wall Street
    story.append(Paragraph("Question & Answer Session: Key Takeaways", h2_style))
    story.append(Paragraph(
        "<b>Analyst (Morgan Stanley):</b> Can management clarify inventory levels heading into the holiday season and full-year CapEx expectations?<br/>"
        "<b>CFO Response:</b> Inventory ended at <b>$3,100 million</b>, up just 1.5% versus last year, reflecting lean operational discipline. "
        "Our full-year 2025 CapEx target remains strictly bounded at <b>$950 million</b>, focused on automated micro-fulfillment centers.",
        body_style
    ))
    story.append(Spacer(1, 10))

    story.append(Paragraph("<b>Analyst (Goldman Sachs):</b> What is the updated full-year fiscal 2025 net sales and earnings guidance?<br/>"
        "<b>CEO Response:</b> We are raising our full-year net sales guidance to between <b>$49,200 million and $50,000 million</b> (prior outlook: $48,500M - $49,500M). "
        "Full-year diluted EPS is guided between <b>$4.15 and $4.30 per share</b>.",
        body_style
    ))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Supply Chain and Shrinkage Risk Factors", h2_style))
    story.append(Paragraph(
        "Management highlighted inventory shrinkage (theft and damage) reduced gross margins by 25 basis points in Q3. "
        "Investments in RFID tracking and automated self-checkout loss prevention are expected to recoup 15 basis points of margin in fiscal 2026.",
        body_style
    ))

    doc.build(story)
    print(f"✅ Creado: {pdf_path}")

if __name__ == "__main__":
    generate_techcorp_pdf()
    generate_retail_pdf()

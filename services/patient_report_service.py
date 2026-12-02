"""Generate a formal PDF report from the simplified inference result."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Iterable

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable,
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from utils.app_paths import APP_PATHS


@dataclass(frozen=True)
class ReportAttributionItem:
    """One contribution row in the user-facing report."""

    label: str
    alpha: float
    confidence: str = ''
    dominant_roi: str = ''


@dataclass(frozen=True)
class PatientReportPayload:
    """All content required to render one PDF report."""

    language: str
    patient_name: str
    patient_id: str
    generated_at: datetime
    nifti_path: str
    nifti_shape: tuple[int, ...]
    model_directory: str
    model_key: str
    classification_result: str
    confidence_label: str
    confidence_probability: float
    roi_items: tuple[ReportAttributionItem, ...] = field(default_factory=tuple)
    whole_brain_items: tuple[ReportAttributionItem, ...] = field(default_factory=tuple)
    constellation_items: tuple[ReportAttributionItem, ...] = field(default_factory=tuple)
    axial_image_path: str = ''
    coronal_image_path: str = ''
    sagittal_image_path: str = ''


@dataclass(frozen=True)
class ReportFonts:
    """Registered formal font families used by the report."""

    sans: str
    sans_bold: str
    serif: str
    serif_bold: str
    unicode: str
    unicode_bold: str


def _register_ttf(name: str, candidates: tuple[Path, ...], *, subfont_index: int = 0) -> str | None:
    try:
        pdfmetrics.getFont(name)
        return name
    except KeyError:
        pass
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            pdfmetrics.registerFont(TTFont(name, str(candidate), subfontIndex=subfont_index))
            return name
        except Exception:
            continue
    return None


def _register_fonts(language: str) -> ReportFonts:
    """Register formal Chinese and Latin font families available on the host."""
    windows_fonts = Path('C:/Windows/Fonts')
    linux_truetype = Path('/usr/share/fonts/truetype')
    linux_opentype = Path('/usr/share/fonts/opentype')

    cjk_sans = _register_ttf('ADReportHei', (
        windows_fonts / 'simhei.ttf',
        windows_fonts / 'msyh.ttc',
        linux_opentype / 'noto/NotoSansCJK-Regular.ttc',
    ))
    cjk_sans_bold = _register_ttf('ADReportHeiBold', (
        windows_fonts / 'simhei.ttf',
        windows_fonts / 'msyhbd.ttc',
        linux_opentype / 'noto/NotoSansCJK-Bold.ttc',
    ))
    cjk_serif = _register_ttf('ADReportSong', (
        windows_fonts / 'simsun.ttc',
        windows_fonts / 'simsun.ttf',
        linux_opentype / 'noto/NotoSerifCJK-Regular.ttc',
        linux_truetype / 'arphic/uming.ttc',
    ))
    cjk_serif_bold = _register_ttf('ADReportSongBold', (
        windows_fonts / 'simhei.ttf',
        windows_fonts / 'msyhbd.ttc',
        linux_opentype / 'noto/NotoSerifCJK-Bold.ttc',
    ))
    latin_sans = _register_ttf('ADReportArial', (
        windows_fonts / 'arial.ttf',
        linux_truetype / 'liberation/LiberationSans-Regular.ttf',
    ))
    latin_sans_bold = _register_ttf('ADReportArialBold', (
        windows_fonts / 'arialbd.ttf',
        linux_truetype / 'liberation/LiberationSans-Bold.ttf',
    ))
    latin_serif = _register_ttf('ADReportTimes', (
        windows_fonts / 'times.ttf',
        windows_fonts / 'timesnewroman.ttf',
        linux_truetype / 'liberation/LiberationSerif-Regular.ttf',
    ))
    latin_serif_bold = _register_ttf('ADReportTimesBold', (
        windows_fonts / 'timesbd.ttf',
        windows_fonts / 'timesnewromanbold.ttf',
        linux_truetype / 'liberation/LiberationSerif-Bold.ttf',
    ))

    try:
        pdfmetrics.getFont('STSong-Light')
    except KeyError:
        pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))

    unicode_font = cjk_serif or cjk_sans or 'STSong-Light'
    unicode_bold = cjk_serif_bold or cjk_sans_bold or unicode_font
    if str(language).lower().startswith('zh'):
        return ReportFonts(
            sans=cjk_sans or unicode_font,
            sans_bold=cjk_sans_bold or cjk_sans or unicode_bold,
            serif=cjk_serif or unicode_font,
            serif_bold=cjk_serif_bold or cjk_serif or unicode_bold,
            unicode=unicode_font,
            unicode_bold=unicode_bold,
        )
    return ReportFonts(
        sans=latin_sans or 'Helvetica',
        sans_bold=latin_sans_bold or 'Helvetica-Bold',
        serif=latin_serif or 'Times-Roman',
        serif_bold=latin_serif_bold or 'Times-Bold',
        unicode=unicode_font,
        unicode_bold=unicode_bold,
    )


def _contains_cjk(text: object) -> bool:
    value = str(text if text is not None else '')
    return any(
        '\u3400' <= char <= '\u4dbf'
        or '\u4e00' <= char <= '\u9fff'
        or '\uf900' <= char <= '\ufaff'
        for char in value
    )


def _font_for_text(text: object, primary_font: str, unicode_font: str) -> str:
    return unicode_font if _contains_cjk(text) else primary_font


class ContributionChart(Flowable):
    """Formal contribution chart used by the generated PDF."""

    def __init__(
        self,
        title: str,
        items: Iterable[ReportAttributionItem],
        *,
        width: float,
        height: float,
        title_font_name: str,
        title_bold_font_name: str,
        body_font_name: str,
        unicode_font_name: str,
        contribution_title: str,
        confidence_title: str = '',
        dominant_roi_title: str = '',
        empty_text: str = '',
    ) -> None:
        super().__init__()
        self.title = str(title)
        self.items = list(items)
        self.width = float(width)
        self.height = float(height)
        self.title_font_name = str(title_font_name)
        self.title_bold_font_name = str(title_bold_font_name)
        self.body_font_name = str(body_font_name)
        self.unicode_font_name = str(unicode_font_name)
        self.contribution_title = str(contribution_title)
        self.confidence_title = str(confidence_title)
        self.dominant_roi_title = str(dominant_roi_title)
        self.empty_text = str(empty_text)

    @staticmethod
    def _format_per_mille(alpha: float) -> str:
        value = abs(float(alpha)) * 1000.0
        text = f'{value:.1f}' if value >= 10.0 else f'{value:.2f}'
        return f'{text.rstrip("0").rstrip(".")}‰'

    def _font_for_value(self, text: object) -> str:
        return _font_for_text(text, self.body_font_name, self.unicode_font_name)

    def _fit_text(self, canvas, text: str, max_width: float, font_size: float) -> tuple[str, str]:
        value = str(text)
        font_name = self._font_for_value(value)
        if canvas.stringWidth(value, font_name, font_size) <= max_width:
            return value, font_name
        suffix = '...'
        while value and canvas.stringWidth(value + suffix, font_name, font_size) > max_width:
            value = value[:-1]
        return (value + suffix if value else suffix), font_name

    def _display_label(self, item: ReportAttributionItem) -> str:
        if not item.dominant_roi:
            return item.label
        return f'{item.label} - {self.dominant_roi_title}: {item.dominant_roi}'

    def draw(self) -> None:
        canvas = self.canv
        width = self.width
        height = self.height
        canvas.saveState()

        canvas.setFillColor(colors.HexColor('#fcfdff'))
        canvas.setStrokeColor(colors.HexColor('#b8c3d0'))
        canvas.setLineWidth(0.65)
        canvas.roundRect(0, 0, width, height, 4, fill=1, stroke=1)

        clip_path = canvas.beginPath()
        clip_path.rect(1.5, 1.5, max(1.0, width - 3.0), max(1.0, height - 3.0))
        canvas.clipPath(clip_path, stroke=0, fill=0)

        left_padding = 12.0
        right_padding = 12.0
        canvas.setFillColor(colors.HexColor('#111827'))
        canvas.setFont(self.title_bold_font_name, 11.2)
        canvas.drawString(left_padding, height - 20.0, self.title)

        contribution_width = 62.0
        confidence_width = 58.0 if self.confidence_title else 0.0
        column_gap = 8.0
        confidence_x = width - right_padding - confidence_width
        contribution_x = (
            confidence_x - column_gap - contribution_width
            if confidence_width
            else width - right_padding - contribution_width
        )
        canvas.setFillColor(colors.HexColor('#465366'))
        canvas.setFont(self.title_font_name, 7.8)
        canvas.drawRightString(contribution_x + contribution_width, height - 39.0, self.contribution_title)
        if self.confidence_title:
            canvas.drawRightString(confidence_x + confidence_width, height - 39.0, self.confidence_title)

        if not self.items:
            empty_font = self._font_for_value(self.empty_text)
            canvas.setFillColor(colors.HexColor('#667085'))
            canvas.setFont(empty_font, 9.5)
            canvas.drawCentredString(width / 2.0, height / 2.0, self.empty_text)
            canvas.restoreState()
            return

        max_value = max(abs(float(item.alpha)) for item in self.items) or 1.0
        row_area_top = height - 56.0
        bottom_padding = 13.0
        available_row_height = max(1.0, row_area_top - bottom_padding)
        row_height = available_row_height / max(1, len(self.items))
        row_height = max(14.0, min(19.0, row_height))
        if row_height * len(self.items) > available_row_height:
            row_height = available_row_height / max(1, len(self.items))

        label_width = max(72.0, contribution_x - left_padding - 8.0)
        bar_width = max(60.0, width - left_padding - right_padding)
        label_font_size = max(7.4, min(8.4, row_height * 0.47))
        bar_height = max(4.2, min(5.5, row_height * 0.30))

        for index, item in enumerate(self.items):
            row_y = row_area_top - index * row_height
            label, label_font = self._fit_text(canvas, self._display_label(item), label_width, label_font_size)
            canvas.setFillColor(colors.HexColor('#202939'))
            canvas.setFont(label_font, label_font_size)
            canvas.drawString(left_padding, row_y, label)

            value_text = self._format_per_mille(item.alpha)
            canvas.setFillColor(colors.HexColor('#101828'))
            canvas.setFont(self.title_font_name, 7.9)
            canvas.drawRightString(contribution_x + contribution_width, row_y, value_text)
            if self.confidence_title:
                confidence_text = str(item.confidence or '--')
                canvas.setFillColor(colors.HexColor('#475467'))
                canvas.drawRightString(confidence_x + confidence_width, row_y, confidence_text)

            track_y = row_y - max(8.5, row_height * 0.52)
            track_y = max(bottom_padding - 1.0, track_y)
            canvas.setFillColor(colors.HexColor('#e2e6eb'))
            canvas.roundRect(left_padding, track_y, bar_width, bar_height, bar_height / 2.0, fill=1, stroke=0)
            fill_width = bar_width * abs(float(item.alpha)) / max_value
            if fill_width > 0:
                canvas.setFillColor(colors.HexColor('#b74742') if float(item.alpha) >= 0.0 else colors.HexColor('#3d6fae'))
                canvas.roundRect(
                    left_padding,
                    track_y,
                    min(bar_width, max(2.0, fill_width)),
                    bar_height,
                    bar_height / 2.0,
                    fill=1,
                    stroke=0,
                )

        canvas.restoreState()


def _strings(language: str) -> dict[str, str]:
    zh = str(language).lower().startswith('zh')
    return {
        'title': 'AD Constellation 分析报告' if zh else 'AD Constellation Analysis Report',
        'patient': '患者信息' if zh else 'Patient Information',
        'patient_name': '姓名' if zh else 'Name',
        'patient_id': '患者 ID' if zh else 'Patient ID',
        'generated_at': '生成时间' if zh else 'Generated',
        'scan_model': '影像与模型信息' if zh else 'Imaging and Model Information',
        'nifti': 'NIfTI 文件' if zh else 'NIfTI File',
        'shape': '图像形状' if zh else 'Image Shape',
        'model_dir': '模型目录' if zh else 'Model Directory',
        'model_key': '模型键' if zh else 'Model Key',
        'classification': '分类结果' if zh else 'Classification',
        'confidence': '自信' if zh else 'Confidence',
        'probability': '置信度' if zh else 'Probability',
        'result_summary': '结果摘要' if zh else 'Result Summary',
        'attribution': '归因结果' if zh else 'Attribution Results',
        'roi': 'ROI 归因结果' if zh else 'ROI Attribution',
        'whole_brain': '全脑归因结果' if zh else 'Whole-Brain Attribution',
        'constellation': '星宿归因结果' if zh else 'Constellation Attribution',
        'contribution': '贡献' if zh else 'Contribution',
        'dominant_roi': '主导 ROI' if zh else 'Dominant ROI',
        'brain_views': '星宿图' if zh else 'Constellation Views',
        'brain_views_continued': '星宿图（续）' if zh else 'Constellation Views (continued)',
        'axial': '轴位' if zh else 'Axial',
        'coronal': '冠状位' if zh else 'Coronal',
        'sagittal': '矢状位' if zh else 'Sagittal',
        'empty': '无可展示结果' if zh else 'No result available',
        'note': '红色表示正向贡献，蓝色表示负向贡献。' if zh else 'Red indicates positive contribution; blue indicates negative contribution.',
        'page': '第 {page} 页' if zh else 'Page {page}',
    }


def _paragraph(text: object, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(str(text if text is not None else '')), style)


def _paragraph_with_font(
    text: object,
    style: ParagraphStyle,
    *,
    primary_font: str,
    unicode_font: str,
) -> Paragraph:
    value = str(text if text is not None else '')
    resolved_style = ParagraphStyle(
        f'{style.name}_{"Unicode" if _contains_cjk(value) else "Primary"}',
        parent=style,
        fontName=_font_for_text(value, primary_font, unicode_font),
    )
    return Paragraph(escape(value), resolved_style)


def _info_table(rows, *, fonts: ReportFonts, width: float) -> Table:
    styles = getSampleStyleSheet()
    label_style = ParagraphStyle(
        'InfoLabel', parent=styles['Normal'], fontName=fonts.sans, fontSize=8.5,
        leading=10.8, textColor=colors.HexColor('#344054'),
    )
    value_style = ParagraphStyle(
        'InfoValue', parent=styles['Normal'], fontName=fonts.serif, fontSize=8.6,
        leading=11.5, textColor=colors.HexColor('#101828'), wordWrap='CJK',
    )
    data = []
    for label, value in rows:
        display_value = value or '--'
        data.append([
            _paragraph_with_font(label, label_style, primary_font=fonts.sans, unicode_font=fonts.unicode),
            _paragraph_with_font(display_value, value_style, primary_font=fonts.serif, unicode_font=fonts.unicode),
        ])
    table = Table(data, colWidths=[width * 0.25, width * 0.75], hAlign='LEFT')
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.white),
        ('BOX', (0, 0), (-1, -1), 0.55, colors.HexColor('#c7d0dc')),
        ('LINEBELOW', (0, 0), (-1, -2), 0.3, colors.HexColor('#dfe4ea')),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 9),
        ('RIGHTPADDING', (0, 0), (-1, -1), 9),
        ('TOPPADDING', (0, 0), (-1, -1), 6.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6.5),
    ]))
    return table


def _scaled_image(path_text: str | Path, max_width: float, max_height: float) -> Image | None:
    path = Path(path_text)
    if not path.is_file():
        return None
    image = Image(str(path))
    source_width = float(image.imageWidth or 1.0)
    source_height = float(image.imageHeight or 1.0)
    scale = min(float(max_width) / source_width, float(max_height) / source_height)
    image.drawWidth = source_width * scale
    image.drawHeight = source_height * scale
    return image


def generate_patient_report_pdf(payload: PatientReportPayload, output_path: str | Path) -> str:
    """Create a formal landscape A4 PDF report and return its absolute path."""
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fonts = _register_fonts(payload.language)
    texts = _strings(payload.language)
    page_size = landscape(A4)
    page_width, _page_height = page_size

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'ReportTitle', parent=styles['Title'], fontName=fonts.serif_bold, fontSize=20,
        leading=24, textColor=colors.HexColor('#101828'), alignment=TA_LEFT, spaceAfter=0,
    )
    section_style = ParagraphStyle(
        'Section', parent=styles['Heading2'], fontName=fonts.sans_bold, fontSize=13.2,
        leading=16, textColor=colors.HexColor('#101828'), spaceBefore=1, spaceAfter=6,
    )
    note_style = ParagraphStyle(
        'Note', parent=styles['Normal'], fontName=fonts.serif, fontSize=8.8,
        leading=11.5, textColor=colors.HexColor('#475467'), alignment=TA_LEFT,
    )
    card_label_style = ParagraphStyle(
        'CardLabel', parent=styles['Normal'], fontName=fonts.sans, fontSize=8.5,
        leading=11, textColor=colors.HexColor('#475467'), alignment=TA_CENTER,
    )
    card_value_style = ParagraphStyle(
        'CardValue', parent=styles['Normal'], fontName=fonts.serif_bold, fontSize=16,
        leading=20, textColor=colors.HexColor('#101828'), alignment=TA_CENTER,
    )

    def draw_page(canvas, doc) -> None:
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor('#cbd5e1'))
        canvas.setLineWidth(0.6)
        canvas.line(28 * mm, 13 * mm, page_width - 28 * mm, 13 * mm)
        canvas.setFont(fonts.sans, 7.8)
        canvas.setFillColor(colors.HexColor('#4b5563'))
        canvas.drawString(28 * mm, 8.5 * mm, 'AD Constellation')
        canvas.drawRightString(page_width - 28 * mm, 8.5 * mm, texts['page'].format(page=doc.page))
        canvas.restoreState()

    document = SimpleDocTemplate(
        str(output), pagesize=page_size,
        leftMargin=28 * mm, rightMargin=28 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm,
        title=texts['title'], author='AD Constellation',
    )
    available_width = page_width - document.leftMargin - document.rightMargin
    logo = _scaled_image(APP_PATHS.report_logo_path or '', 20 * mm, 20 * mm)
    header_cells = [Paragraph(texts['title'], title_style)]
    header_widths = [available_width]
    if logo is not None:
        header_cells.append(logo)
        header_widths = [available_width - 24 * mm, 24 * mm]
    header_table = Table([header_cells], colWidths=header_widths, hAlign='LEFT')
    header_table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ALIGN', (-1, 0), (-1, 0), 'RIGHT'),
        ('LEFTPADDING', (0, 0), (-1, -1), 0),
        ('RIGHTPADDING', (0, 0), (-1, -1), 0),
        ('TOPPADDING', (0, 0), (-1, -1), 0),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 0),
    ]))
    story = [
        header_table,
        Spacer(1, 2.5 * mm),
        HRFlowable(width='100%', thickness=0.8, color=colors.HexColor('#98a2b3'), spaceBefore=0, spaceAfter=6 * mm),
    ]

    patient_table = _info_table([
        (texts['patient_name'], payload.patient_name),
        (texts['patient_id'], payload.patient_id),
        (texts['generated_at'], payload.generated_at.strftime('%Y-%m-%d %H:%M:%S')),
    ], fonts=fonts, width=available_width * 0.46)
    scan_table = _info_table([
        (texts['nifti'], payload.nifti_path),
        (texts['shape'], ' × '.join(str(value) for value in payload.nifti_shape) or '--'),
        (texts['model_dir'], payload.model_directory),
        (texts['model_key'], payload.model_key),
    ], fonts=fonts, width=available_width * 0.52)
    info_table = Table(
        [[[Paragraph(texts['patient'], section_style), patient_table],
          [Paragraph(texts['scan_model'], section_style), scan_table]]],
        colWidths=[available_width * 0.46, available_width * 0.52], hAlign='LEFT',
    )
    info_table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 0),
        ('RIGHTPADDING', (0, 0), (0, -1), 10),
        ('RIGHTPADDING', (1, 0), (1, -1), 0),
        ('TOPPADDING', (0, 0), (-1, -1), 0),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 0),
    ]))
    story.extend([info_table, Spacer(1, 8 * mm), Paragraph(texts['result_summary'], section_style)])

    summary_data = [
        [
            _paragraph_with_font(texts['classification'], card_label_style, primary_font=fonts.sans, unicode_font=fonts.unicode),
            _paragraph_with_font(texts['confidence'], card_label_style, primary_font=fonts.sans, unicode_font=fonts.unicode),
            _paragraph_with_font(texts['probability'], card_label_style, primary_font=fonts.sans, unicode_font=fonts.unicode),
        ],
        [
            _paragraph_with_font(payload.classification_result, card_value_style, primary_font=fonts.serif_bold, unicode_font=fonts.unicode_bold),
            _paragraph_with_font(payload.confidence_label, card_value_style, primary_font=fonts.serif_bold, unicode_font=fonts.unicode_bold),
            _paragraph_with_font(f'{payload.confidence_probability:.3f}', card_value_style, primary_font=fonts.serif_bold, unicode_font=fonts.unicode_bold),
        ],
    ]
    summary_table = Table(summary_data, colWidths=[available_width / 3.0] * 3, rowHeights=[24, 48])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#eef1f5')),
        ('BACKGROUND', (0, 1), (-1, 1), colors.white),
        ('BOX', (0, 0), (-1, -1), 0.65, colors.HexColor('#b8c3d0')),
        ('INNERGRID', (0, 0), (-1, -1), 0.35, colors.HexColor('#d5dbe3')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.extend([summary_table, PageBreak()])

    story.extend([
        Paragraph(texts['attribution'], section_style),
        _paragraph_with_font(texts['note'], note_style, primary_font=fonts.serif, unicode_font=fonts.unicode),
        Spacer(1, 4 * mm),
    ])
    half_width = (available_width - 8 * mm) / 2.0
    top_charts = Table([[ContributionChart(
        texts['roi'], payload.roi_items, width=half_width, height=198,
        title_font_name=fonts.sans, title_bold_font_name=fonts.sans_bold,
        body_font_name=fonts.serif, unicode_font_name=fonts.unicode,
        contribution_title=texts['contribution'], empty_text=texts['empty'],
    ), ContributionChart(
        texts['whole_brain'], payload.whole_brain_items, width=half_width, height=198,
        title_font_name=fonts.sans, title_bold_font_name=fonts.sans_bold,
        body_font_name=fonts.serif, unicode_font_name=fonts.unicode,
        contribution_title=texts['contribution'], empty_text=texts['empty'],
    )]], colWidths=[half_width, half_width])
    top_charts.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (0, 0), 0),
        ('RIGHTPADDING', (0, 0), (0, 0), 4 * mm),
        ('LEFTPADDING', (1, 0), (1, 0), 4 * mm),
        ('RIGHTPADDING', (1, 0), (1, 0), 0),
        ('TOPPADDING', (0, 0), (-1, -1), 0),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 0),
    ]))
    story.extend([
        top_charts,
        Spacer(1, 3 * mm),
        ContributionChart(
            texts['constellation'], payload.constellation_items, width=available_width, height=210,
            title_font_name=fonts.sans, title_bold_font_name=fonts.sans_bold,
            body_font_name=fonts.serif, unicode_font_name=fonts.unicode,
            contribution_title=texts['contribution'], confidence_title=texts['confidence'],
            dominant_roi_title=texts['dominant_roi'], empty_text=texts['empty'],
        ),
        PageBreak(),
        Paragraph(texts['brain_views'], section_style),
        Spacer(1, 3 * mm),
    ])

    # Large, high-resolution constellation images: two views on one page and one full-width view.
    two_view_width = (available_width - 8 * mm) / 2.0
    two_view_height = 125 * mm
    two_images = []
    two_captions = []
    for caption, image_path in (
        (texts['axial'], payload.axial_image_path),
        (texts['coronal'], payload.coronal_image_path),
    ):
        image = _scaled_image(image_path, two_view_width, two_view_height)
        two_images.append(image or _paragraph(texts['empty'], note_style))
        two_captions.append(_paragraph(caption, ParagraphStyle(
            f'Caption{caption}', fontName=fonts.sans_bold, fontSize=9.5, leading=12,
            textColor=colors.black, alignment=TA_CENTER,
        )))
    two_view_table = Table([two_images, two_captions], colWidths=[two_view_width] * 2)
    two_view_table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('LEFTPADDING', (0, 0), (0, -1), 0),
        ('RIGHTPADDING', (0, 0), (0, -1), 4 * mm),
        ('LEFTPADDING', (1, 0), (1, -1), 4 * mm),
        ('RIGHTPADDING', (1, 0), (1, -1), 0),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.extend([two_view_table, PageBreak(), Paragraph(texts['brain_views_continued'], section_style), Spacer(1, 3 * mm)])

    sagittal = _scaled_image(payload.sagittal_image_path, available_width, 145 * mm)
    if sagittal is None:
        story.append(_paragraph(texts['empty'], note_style))
    else:
        sagittal_table = Table(
            [[sagittal], [_paragraph(texts['sagittal'], ParagraphStyle(
                'SagittalCaption', fontName=fonts.sans_bold, fontSize=9.5, leading=12,
                textColor=colors.black, alignment=TA_CENTER,
            ))]],
            colWidths=[available_width], hAlign='CENTER',
        )
        sagittal_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('LEFTPADDING', (0, 0), (-1, -1), 0),
            ('RIGHTPADDING', (0, 0), (-1, -1), 0),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ]))
        story.append(sagittal_table)

    document.build(story, onFirstPage=draw_page, onLaterPages=draw_page)
    return str(output)

const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const path = require("path");

const { FaExclamationTriangle, FaBullseye, FaDatabase, FaCogs, FaChartBar, FaBrain, FaShieldAlt, FaCheckCircle, FaBookOpen } = require("react-icons/fa");

function renderIconSvg(IconComponent, color = "#000000", size = 256) {
  return ReactDOMServer.renderToStaticMarkup(
    React.createElement(IconComponent, { color, size: String(size) })
  );
}

async function iconToBase64Png(IconComponent, color, size = 256) {
  const svg = renderIconSvg(IconComponent, color, size);
  const pngBuffer = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + pngBuffer.toString("base64");
}

const OUT = path.join("C:", "Claude", "424_Project", "outputs");
const img = (name) => path.join(OUT, name);

// Medical / dermatology palette — deep teal + warm coral accent
const C = {
  dark:       "0F2027",
  darkTeal:   "143642",
  teal:       "0E7C86",
  lightTeal:  "2EC4B6",
  mint:       "CBF3F0",
  white:      "FFFFFF",
  offWhite:   "F7FAFA",
  warmGray:   "F0EDEE",
  midGray:    "7B8794",
  bodyText:   "2D3748",
  darkText:   "1A202C",
  coral:      "E76F51",
  gold:       "E9C46A",
  green:      "2A9D8F",
};

const makeShadow = () => ({ type: "outer", blur: 5, offset: 2, angle: 135, color: "000000", opacity: 0.10 });

function addFooter(slide, pres, num, total) {
  slide.addShape(pres.shapes.RECTANGLE, { x: 0, y: 5.35, w: 10, h: 0.275, fill: { color: C.darkTeal } });
  slide.addText("CSE 424 \u2014 Pattern Recognition", { x: 0.5, y: 5.35, w: 5, h: 0.275, fontSize: 8, fontFace: "Calibri", color: C.midGray, valign: "middle", margin: 0 });
  slide.addText(`${num} / ${total}`, { x: 8.5, y: 5.35, w: 1, h: 0.275, fontSize: 9, fontFace: "Calibri", color: C.midGray, align: "right", valign: "middle", margin: 0 });
}

function addHeader(slide, pres, iconData, title) {
  slide.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 10, h: 0.85, fill: { color: C.darkTeal } });
  if (iconData) slide.addImage({ data: iconData, x: 0.45, y: 0.18, w: 0.42, h: 0.42 });
  slide.addText(title, {
    x: iconData ? 1.0 : 0.5, y: 0, w: 8.5, h: 0.85,
    fontSize: 24, fontFace: "Georgia", color: C.white, bold: true, valign: "middle", margin: 0
  });
}

async function main() {
  let pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  pres.author = "MD Mostofa Shahriar Sajib Sharker, Mohima Rahman";
  pres.title = "Multi-class Skin Lesion Pattern Recognition with Comparative XAI";

  const TOTAL = 10;

  const icons = {
    motivation: await iconToBase64Png(FaExclamationTriangle, "#2EC4B6", 256),
    objective:  await iconToBase64Png(FaBullseye, "#2EC4B6", 256),
    data:       await iconToBase64Png(FaDatabase, "#2EC4B6", 256),
    method:     await iconToBase64Png(FaCogs, "#2EC4B6", 256),
    results:    await iconToBase64Png(FaChartBar, "#2EC4B6", 256),
    xai:        await iconToBase64Png(FaBrain, "#2EC4B6", 256),
    robust:     await iconToBase64Png(FaShieldAlt, "#2EC4B6", 256),
    conclude:   await iconToBase64Png(FaCheckCircle, "#2EC4B6", 256),
    ref:        await iconToBase64Png(FaBookOpen, "#2EC4B6", 256),
  };

  // ============================================================
  // SLIDE 1: TITLE
  // ============================================================
  let s1 = pres.addSlide();
  s1.background = { color: C.dark };
  s1.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 10, h: 0.05, fill: { color: C.teal } });

  s1.addText("Multi-class Skin Lesion\nPattern Recognition", {
    x: 0.7, y: 0.6, w: 5.2, h: 1.5,
    fontSize: 34, fontFace: "Georgia", color: C.white, bold: true, valign: "middle", lineSpacingMultiple: 1.1, margin: 0
  });
  s1.addText("with Comparative Explainable AI", {
    x: 0.7, y: 2.1, w: 5.2, h: 0.5,
    fontSize: 20, fontFace: "Georgia", color: C.lightTeal, italic: true, margin: 0
  });

  s1.addText("CSE 424 \u2014 Pattern Recognition  |  Spring 2026", {
    x: 0.7, y: 2.85, w: 5, h: 0.3,
    fontSize: 12, fontFace: "Calibri", color: C.midGray, margin: 0
  });
  s1.addText([
    { text: "MD Mostofa Shahriar Sajib Sharker", options: { bold: true, fontSize: 13, color: C.mint, breakLine: true } },
    { text: "ID: 22201213", options: { fontSize: 10, color: C.midGray, breakLine: true } },
    { text: "Mohima Rahman", options: { bold: true, fontSize: 13, color: C.mint, breakLine: true } },
    { text: "ID: 22299371", options: { fontSize: 10, color: C.midGray } },
  ], { x: 0.7, y: 3.35, w: 5, h: 1.3, fontFace: "Calibri", valign: "top", paraSpaceAfter: 2, margin: 0 });

  s1.addImage({ path: img("eda_class_distribution.svg"), x: 6.0, y: 0.6, w: 3.6, h: 0.98 });
  s1.addImage({ path: img("roc_curves_ham10000.svg"), x: 6.5, y: 1.8, w: 2.6, h: 2.08 });
  s1.addShape(pres.shapes.RECTANGLE, { x: 0, y: 5.575, w: 10, h: 0.05, fill: { color: C.teal } });


  // ============================================================
  // SLIDE 2: INTRODUCTION & MOTIVATION
  // ============================================================
  let s2 = pres.addSlide();
  s2.background = { color: C.offWhite };
  addHeader(s2, pres, icons.motivation, "Introduction & Motivation");

  s2.addShape(pres.shapes.RECTANGLE, { x: 0.5, y: 1.1, w: 4.3, h: 3.9, fill: { color: C.white }, shadow: makeShadow() });
  s2.addShape(pres.shapes.RECTANGLE, { x: 0.5, y: 1.1, w: 0.07, h: 3.9, fill: { color: C.coral } });
  s2.addText("The Problem", {
    x: 0.75, y: 1.2, w: 3.8, h: 0.35,
    fontSize: 16, fontFace: "Georgia", color: C.darkText, bold: true, margin: 0
  });
  s2.addText([
    { text: "Skin cancer: most common cancer globally", options: { bullet: true, breakLine: true, fontSize: 13, color: C.bodyText } },
    { text: "5+ million cases diagnosed annually (US alone)", options: { bullet: true, breakLine: true, fontSize: 13, color: C.bodyText } },
    { text: "Early detection \u2192 5-year survival >95%", options: { bullet: true, breakLine: true, fontSize: 13, color: C.bodyText } },
    { text: "Dermoscopy + Deep Learning shows promise", options: { bullet: true, breakLine: true, fontSize: 13, color: C.bodyText } },
    { text: "But DL models remain \u201Cblack boxes\u201D", options: { bullet: true, fontSize: 13, color: C.coral, bold: true } },
  ], { x: 0.75, y: 1.7, w: 3.8, h: 3.1, fontFace: "Calibri", valign: "top", paraSpaceAfter: 8, margin: 0 });

  s2.addShape(pres.shapes.RECTANGLE, { x: 5.2, y: 1.1, w: 4.3, h: 3.9, fill: { color: C.white }, shadow: makeShadow() });
  s2.addShape(pres.shapes.RECTANGLE, { x: 5.2, y: 1.1, w: 0.07, h: 3.9, fill: { color: C.teal } });
  s2.addText("Research Gap", {
    x: 5.45, y: 1.2, w: 3.8, h: 0.35,
    fontSize: 16, fontFace: "Georgia", color: C.darkText, bold: true, margin: 0
  });
  s2.addText([
    { text: "Clinical adoption requires explainability", options: { bullet: true, breakLine: true, fontSize: 13, color: C.bodyText } },
    { text: "Most studies use only 1 XAI method", options: { bullet: true, breakLine: true, fontSize: 13, color: C.bodyText } },
    { text: "No systematic comparison across methods", options: { bullet: true, breakLine: true, fontSize: 13, color: C.bodyText } },
    { text: "Limited cross-dataset generalization testing", options: { bullet: true, breakLine: true, fontSize: 13, color: C.bodyText } },
    { text: "Our work: comparative XAI + external validation", options: { bullet: true, fontSize: 13, color: C.teal, bold: true } },
  ], { x: 5.45, y: 1.7, w: 3.8, h: 3.1, fontFace: "Calibri", valign: "top", paraSpaceAfter: 8, margin: 0 });

  addFooter(s2, pres, 2, TOTAL);


  // ============================================================
  // SLIDE 3: RESEARCH OBJECTIVES
  // ============================================================
  let s3 = pres.addSlide();
  s3.background = { color: C.offWhite };
  addHeader(s3, pres, icons.objective, "Research Objectives");

  const objectives = [
    { num: "01", title: "Classify", desc: "Robust 7-class skin lesion classifier using EfficientNet-B0 with transfer learning on HAM10000", color: C.teal },
    { num: "02", title: "Compare", desc: "Systematic comparison of 5 XAI methods (Grad-CAM++, Integrated Gradients, Guided Backprop, SmoothGrad, LIME)", color: C.coral },
    { num: "03", title: "Quantify", desc: "Inter-method agreement via Pearson correlation & IoU of top-20% attributions", color: C.teal },
    { num: "04", title: "Validate", desc: "Cross-dataset generalization on ISIC 2019 (external, unseen during training)", color: C.coral },
  ];

  for (let i = 0; i < 4; i++) {
    const col = i % 2;
    const row = Math.floor(i / 2);
    const x = 0.5 + col * 4.7;
    const y = 1.15 + row * 2.05;
    const obj = objectives[i];

    s3.addShape(pres.shapes.RECTANGLE, { x, y, w: 4.3, h: 1.75, fill: { color: C.white }, shadow: makeShadow() });
    s3.addShape(pres.shapes.RECTANGLE, { x, y, w: 0.07, h: 1.75, fill: { color: obj.color } });
    s3.addText(obj.num, {
      x: x + 0.25, y: y + 0.15, w: 0.55, h: 0.4,
      fontSize: 22, fontFace: "Georgia", color: obj.color, bold: true, margin: 0
    });
    s3.addText(obj.title, {
      x: x + 0.8, y: y + 0.15, w: 3.2, h: 0.4,
      fontSize: 18, fontFace: "Georgia", color: C.darkText, bold: true, margin: 0, valign: "middle"
    });
    s3.addText(obj.desc, {
      x: x + 0.25, y: y + 0.65, w: 3.8, h: 0.95,
      fontSize: 12, fontFace: "Calibri", color: C.bodyText, valign: "top", margin: 0
    });
  }
  addFooter(s3, pres, 3, TOTAL);


  // ============================================================
  // SLIDE 4: DATASET & EDA
  // ============================================================
  let s4 = pres.addSlide();
  s4.background = { color: C.offWhite };
  addHeader(s4, pres, icons.data, "Dataset & Exploratory Data Analysis");

  s4.addShape(pres.shapes.RECTANGLE, { x: 0.5, y: 1.1, w: 4.0, h: 1.4, fill: { color: C.white }, shadow: makeShadow() });
  s4.addShape(pres.shapes.RECTANGLE, { x: 0.5, y: 1.1, w: 0.07, h: 1.4, fill: { color: C.teal } });
  s4.addText("HAM10000 (Primary)", {
    x: 0.75, y: 1.18, w: 3.5, h: 0.3,
    fontSize: 13, fontFace: "Georgia", color: C.darkText, bold: true, margin: 0
  });
  s4.addText([
    { text: "10,015 dermoscopic images, 7 classes", options: { bullet: true, breakLine: true, fontSize: 11, color: C.bodyText } },
    { text: "Severe imbalance: 58:1 ratio (nv vs. df)", options: { bullet: true, breakLine: true, fontSize: 11, color: C.bodyText } },
    { text: "Patient-level splits (StratifiedGroupKFold)", options: { bullet: true, fontSize: 11, color: C.teal, bold: true } },
  ], { x: 0.75, y: 1.52, w: 3.5, h: 0.85, fontFace: "Calibri", valign: "top", paraSpaceAfter: 2, margin: 0 });

  s4.addShape(pres.shapes.RECTANGLE, { x: 0.5, y: 2.7, w: 4.0, h: 1.3, fill: { color: C.white }, shadow: makeShadow() });
  s4.addShape(pres.shapes.RECTANGLE, { x: 0.5, y: 2.7, w: 0.07, h: 1.3, fill: { color: C.gold } });
  s4.addText("ISIC 2019 (External Validation)", {
    x: 0.75, y: 2.78, w: 3.5, h: 0.3,
    fontSize: 13, fontFace: "Georgia", color: C.darkText, bold: true, margin: 0
  });
  s4.addText([
    { text: "1,325 images \u2014 stratified subset (200/class)", options: { bullet: true, breakLine: true, fontSize: 11, color: C.bodyText } },
    { text: "Different scanners & acquisition sites", options: { bullet: true, breakLine: true, fontSize: 11, color: C.bodyText } },
    { text: "Zero overlap with training data", options: { bullet: true, fontSize: 11, color: C.gold, bold: true } },
  ], { x: 0.75, y: 3.12, w: 3.5, h: 0.75, fontFace: "Calibri", valign: "top", paraSpaceAfter: 2, margin: 0 });

  s4.addImage({ path: img("distribution_shift_psi_jsd.svg"), x: 0.5, y: 4.15, w: 3.2, h: 1.13 });
  s4.addText("Fig. 3: PSI & JSD between datasets", {
    x: 0.5, y: 5.12, w: 3.2, h: 0.18, fontSize: 7, fontFace: "Calibri", color: C.midGray, italic: true, align: "center", margin: 0
  });

  s4.addImage({ path: img("eda_class_distribution.svg"), x: 4.8, y: 1.1, w: 4.8, h: 1.31 });
  s4.addText("Fig. 1: Class distribution and train/val/test splits", {
    x: 4.8, y: 2.41, w: 4.8, h: 0.18, fontSize: 7, fontFace: "Calibri", color: C.midGray, italic: true, align: "center", margin: 0
  });

  s4.addImage({ path: img("feature_space_tsne.svg"), x: 4.8, y: 2.75, w: 2.2, h: 1.76 });
  s4.addText("Fig. 2: t-SNE feature space", {
    x: 4.8, y: 4.51, w: 2.2, h: 0.18, fontSize: 7, fontFace: "Calibri", color: C.midGray, italic: true, align: "center", margin: 0
  });

  s4.addImage({ path: img("feature_space_umap.svg"), x: 7.3, y: 2.75, w: 2.2, h: 1.76 });
  s4.addText("Fig. 4: UMAP feature space", {
    x: 7.3, y: 4.51, w: 2.2, h: 0.18, fontSize: 7, fontFace: "Calibri", color: C.midGray, italic: true, align: "center", margin: 0
  });

  addFooter(s4, pres, 4, TOTAL);


  // ============================================================
  // SLIDE 5: METHODOLOGY
  // ============================================================
  let s5 = pres.addSlide();
  s5.background = { color: C.offWhite };
  addHeader(s5, pres, icons.method, "Methodology");

  const steps = [
    { label: "Input\n224\u00D7224", color: C.midGray },
    { label: "EfficientNet\n-B0", color: C.darkTeal },
    { label: "BN + Drop\nFC(256)", color: C.teal },
    { label: "BN + Drop\nFC(7)", color: C.teal },
    { label: "Softmax\n7 Classes", color: C.green },
  ];
  for (let i = 0; i < steps.length; i++) {
    const bx = 0.5 + i * 1.9;
    s5.addShape(pres.shapes.RECTANGLE, { x: bx, y: 1.05, w: 1.5, h: 0.65, fill: { color: steps[i].color }, shadow: makeShadow() });
    s5.addText(steps[i].label, {
      x: bx, y: 1.05, w: 1.5, h: 0.65,
      fontSize: 10, fontFace: "Calibri", color: C.white, bold: true, align: "center", valign: "middle", margin: 0
    });
    if (i < steps.length - 1) {
      s5.addText("\u2192", {
        x: bx + 1.5, y: 1.05, w: 0.4, h: 0.65,
        fontSize: 18, color: C.midGray, align: "center", valign: "middle", margin: 0
      });
    }
  }

  s5.addShape(pres.shapes.RECTANGLE, { x: 0.5, y: 1.95, w: 2.6, h: 2.9, fill: { color: C.white }, shadow: makeShadow() });
  s5.addShape(pres.shapes.RECTANGLE, { x: 0.5, y: 1.95, w: 0.07, h: 2.9, fill: { color: C.teal } });
  s5.addText("Training Strategy", {
    x: 0.75, y: 2.02, w: 2.1, h: 0.3,
    fontSize: 13, fontFace: "Georgia", color: C.darkText, bold: true, margin: 0
  });
  s5.addText([
    { text: "Focal Loss (\u03B3=2) + class weights", options: { bullet: true, breakLine: true, fontSize: 10, color: C.bodyText } },
    { text: "WeightedRandomSampler", options: { bullet: true, breakLine: true, fontSize: 10, color: C.bodyText } },
    { text: "3-fold stratified group CV", options: { bullet: true, breakLine: true, fontSize: 10, color: C.bodyText } },
    { text: "Early stopping on val Macro F1", options: { bullet: true, breakLine: true, fontSize: 10, color: C.bodyText } },
    { text: "Cosine annealing LR schedule", options: { bullet: true, fontSize: 10, color: C.bodyText } },
  ], { x: 0.75, y: 2.38, w: 2.1, h: 2.3, fontFace: "Calibri", valign: "top", paraSpaceAfter: 4, margin: 0 });

  s5.addShape(pres.shapes.RECTANGLE, { x: 3.35, y: 1.95, w: 2.3, h: 2.9, fill: { color: C.white }, shadow: makeShadow() });
  s5.addShape(pres.shapes.RECTANGLE, { x: 3.35, y: 1.95, w: 0.07, h: 2.9, fill: { color: C.coral } });
  s5.addText("Augmentation", {
    x: 3.6, y: 2.02, w: 1.8, h: 0.3,
    fontSize: 13, fontFace: "Georgia", color: C.darkText, bold: true, margin: 0
  });
  s5.addText([
    { text: "Albumentations library", options: { bullet: true, breakLine: true, fontSize: 10, color: C.bodyText } },
    { text: "Random flips + 90\u00B0 rotations", options: { bullet: true, breakLine: true, fontSize: 10, color: C.bodyText } },
    { text: "ShiftScaleRotate (30\u00B0)", options: { bullet: true, breakLine: true, fontSize: 10, color: C.bodyText } },
    { text: "Brightness/contrast jitter", options: { bullet: true, breakLine: true, fontSize: 10, color: C.bodyText } },
    { text: "CoarseDropout (cutout)", options: { bullet: true, fontSize: 10, color: C.bodyText } },
  ], { x: 3.6, y: 2.38, w: 1.8, h: 2.3, fontFace: "Calibri", valign: "top", paraSpaceAfter: 4, margin: 0 });

  s5.addImage({ path: img("training_history.svg"), x: 5.9, y: 1.95, w: 3.7, h: 1.32 });
  s5.addText("Fig. 5: Training curves \u2014 Loss & Macro F1 (last fold)", {
    x: 5.9, y: 3.27, w: 3.7, h: 0.18, fontSize: 7, fontFace: "Calibri", color: C.midGray, italic: true, align: "center", margin: 0
  });

  s5.addShape(pres.shapes.RECTANGLE, { x: 5.9, y: 3.6, w: 3.7, h: 1.25, fill: { color: C.white }, shadow: makeShadow() });
  s5.addShape(pres.shapes.RECTANGLE, { x: 5.9, y: 3.6, w: 0.07, h: 1.25, fill: { color: C.gold } });
  s5.addText("Key Parameters", {
    x: 6.15, y: 3.67, w: 3.2, h: 0.25,
    fontSize: 12, fontFace: "Georgia", color: C.darkText, bold: true, margin: 0
  });
  s5.addText([
    { text: "Backbone: EfficientNet-B0 (4,340,355 params)", options: { bullet: true, breakLine: true, fontSize: 10, color: C.bodyText } },
    { text: "LR: 1e-4, AdamW, weight decay 1e-4", options: { bullet: true, breakLine: true, fontSize: 10, color: C.bodyText } },
    { text: "Gradient clipping (max norm = 1.0)", options: { bullet: true, fontSize: 10, color: C.bodyText } },
  ], { x: 6.15, y: 3.95, w: 3.2, h: 0.8, fontFace: "Calibri", valign: "top", paraSpaceAfter: 2, margin: 0 });

  addFooter(s5, pres, 5, TOTAL);


  // ============================================================
  // SLIDE 6: RESULTS
  // ============================================================
  let s6 = pres.addSlide();
  s6.background = { color: C.offWhite };
  addHeader(s6, pres, icons.results, "Classification Results");

  const th = (t, al) => ({ text: t, options: { fill: { color: C.darkTeal }, color: C.white, bold: true, fontSize: 11, fontFace: "Calibri", align: al || "right" } });
  const td = (t, alt, bold) => ({ text: t, options: { fill: { color: alt ? C.warmGray : C.white }, fontSize: 11, fontFace: "Calibri", color: C.darkText, align: "right", bold: !!bold } });
  const tdl = (t, alt, bold) => ({ text: t, options: { fill: { color: alt ? C.warmGray : C.white }, fontSize: 11, fontFace: "Calibri", color: C.darkText, align: "left", bold: !!bold } });

  const tableRows = [
    [th("Metric", "left"), th("HAM10000"), th("ISIC 2019")],
    [tdl("Macro AUC", false, true),  td("0.904", false), td("0.905", false)],
    [tdl("Balanced Accuracy", true), td("0.649", true),  td("0.581", true)],
    [tdl("Macro F1", false),         td("0.532", false), td("0.579", false)],
    [tdl("Weighted F1", true),       td("0.576", true),  td("0.585", true)],
    [tdl("Accuracy", false),         td("0.542", false), td("0.580", false)],
  ];
  s6.addTable(tableRows, {
    x: 0.5, y: 1.1, w: 4.5,
    colW: [2.0, 1.25, 1.25],
    border: { pt: 0.5, color: C.midGray },
    margin: [3, 6, 3, 6],
  });

  s6.addShape(pres.shapes.RECTANGLE, { x: 0.5, y: 3.1, w: 4.5, h: 0.85, fill: { color: C.darkTeal }, shadow: makeShadow() });
  s6.addText([
    { text: "0.90+", options: { fontSize: 22, fontFace: "Georgia", color: C.lightTeal, bold: true } },
    { text: "  Macro AUC on both datasets", options: { fontSize: 11, fontFace: "Calibri", color: C.white } },
  ], { x: 0.7, y: 3.12, w: 4.1, h: 0.4, valign: "middle", margin: 0 });
  s6.addText([
    { text: "95% CI: ", options: { bold: true, fontSize: 9, color: C.mint } },
    { text: "Macro F1 [0.485, 0.573]  |  Bal. Acc [0.599, 0.701]", options: { fontSize: 9, color: C.midGray } },
  ], { x: 0.7, y: 3.55, w: 4.1, h: 0.3, fontFace: "Calibri", margin: 0 });

  s6.addText("Strong AUC despite moderate accuracy \u2014 expected with 7-class, 58:1 imbalance", {
    x: 0.5, y: 4.1, w: 4.5, h: 0.25, fontSize: 9, fontFace: "Calibri", color: C.bodyText, italic: true, margin: 0
  });

  s6.addImage({ path: img("confusion_matrix_ham10000_norm.svg"), x: 5.3, y: 1.1, w: 2.1, h: 1.81 });
  s6.addText("Fig. 6: Normalized confusion\nmatrix (HAM10000)", {
    x: 5.3, y: 2.91, w: 2.1, h: 0.3, fontSize: 7, fontFace: "Calibri", color: C.midGray, italic: true, align: "center", margin: 0
  });

  s6.addImage({ path: img("roc_curves_ham10000.svg"), x: 7.5, y: 1.1, w: 2.1, h: 1.68 });
  s6.addText("Fig. 7: ROC curves (HAM10000)", {
    x: 7.5, y: 2.78, w: 2.1, h: 0.2, fontSize: 7, fontFace: "Calibri", color: C.midGray, italic: true, align: "center", margin: 0
  });

  s6.addImage({ path: img("generalization_comparison.svg"), x: 5.3, y: 3.2, w: 4.3, h: 1.24 });
  s6.addText("Fig. 8: HAM10000 vs. ISIC 2019 per-class F1 comparison", {
    x: 5.3, y: 4.44, w: 4.3, h: 0.2, fontSize: 7, fontFace: "Calibri", color: C.midGray, italic: true, align: "center", margin: 0
  });

  addFooter(s6, pres, 6, TOTAL);


  // ============================================================
  // SLIDE 7: XAI ANALYSIS
  // ============================================================
  let s7 = pres.addSlide();
  s7.background = { color: C.offWhite };
  addHeader(s7, pres, icons.xai, "Comparative XAI Analysis");

  const xaiMethods = ["Grad-CAM++", "Integrated\nGradients", "Guided\nBackprop", "SmoothGrad", "LIME"];
  const xaiTypes = ["CAM-based", "Attribution", "Gradient", "Gradient", "Perturbation"];
  const xaiColors = [C.teal, C.darkTeal, C.teal, C.darkTeal, C.coral];
  for (let i = 0; i < 5; i++) {
    const bx = 0.5 + i * 1.85;
    s7.addShape(pres.shapes.RECTANGLE, { x: bx, y: 1.05, w: 1.6, h: 0.6, fill: { color: xaiColors[i] }, shadow: makeShadow() });
    s7.addText(xaiMethods[i], {
      x: bx, y: 1.05, w: 1.6, h: 0.4,
      fontSize: 10, fontFace: "Calibri", color: C.white, bold: true, align: "center", valign: "bottom", margin: 0
    });
    s7.addText(xaiTypes[i], {
      x: bx, y: 1.45, w: 1.6, h: 0.2,
      fontSize: 8, fontFace: "Calibri", color: C.mint, italic: true, align: "center", valign: "top", margin: 0
    });
  }

  s7.addImage({ path: img("xai_comparison_0.svg"), x: 0.5, y: 1.8, w: 9.0, h: 1.56 });
  s7.addText("Fig. 9: XAI heatmap comparison for a sample lesion (original + 5 methods)", {
    x: 0.5, y: 3.36, w: 9.0, h: 0.18, fontSize: 7, fontFace: "Calibri", color: C.midGray, italic: true, align: "center", margin: 0
  });

  s7.addImage({ path: img("xai_agreement_matrices.svg"), x: 0.5, y: 3.65, w: 4.0, h: 1.53 });
  s7.addText("Fig. 10: Pearson correlation & IoU agreement matrices", {
    x: 0.5, y: 5.0, w: 4.0, h: 0.18, fontSize: 7, fontFace: "Calibri", color: C.midGray, italic: true, align: "center", margin: 0
  });

  s7.addShape(pres.shapes.RECTANGLE, { x: 4.8, y: 3.65, w: 4.8, h: 1.53, fill: { color: C.white }, shadow: makeShadow() });
  s7.addShape(pres.shapes.RECTANGLE, { x: 4.8, y: 3.65, w: 0.07, h: 1.53, fill: { color: C.gold } });
  s7.addText("Key Findings", {
    x: 5.05, y: 3.72, w: 4.3, h: 0.28,
    fontSize: 14, fontFace: "Georgia", color: C.darkText, bold: true, margin: 0
  });
  s7.addText([
    { text: "Gradient-based methods show higher mutual agreement", options: { bullet: true, breakLine: true, fontSize: 11, color: C.bodyText } },
    { text: "LIME (perturbation-based) diverges most from others", options: { bullet: true, breakLine: true, fontSize: 11, color: C.bodyText } },
    { text: "Consensus maps = more trustworthy explanations", options: { bullet: true, breakLine: true, fontSize: 11, color: C.teal, bold: true } },
    { text: "Sanity checks passed (Adebayo et al., 2018)", options: { bullet: true, fontSize: 11, color: C.green, bold: true } },
  ], { x: 5.05, y: 4.05, w: 4.3, h: 1.0, fontFace: "Calibri", valign: "top", paraSpaceAfter: 3, margin: 0 });

  addFooter(s7, pres, 7, TOTAL);


  // ============================================================
  // SLIDE 8: ROBUSTNESS & GENERALIZATION
  // ============================================================
  let s8 = pres.addSlide();
  s8.background = { color: C.offWhite };
  addHeader(s8, pres, icons.robust, "Robustness & Generalization");

  s8.addShape(pres.shapes.RECTANGLE, { x: 0.5, y: 1.05, w: 9.0, h: 0.6, fill: { color: C.darkTeal }, shadow: makeShadow() });
  s8.addText([
    { text: "Cross-Dataset AUC:  ", options: { fontSize: 12, color: C.midGray } },
    { text: "0.904", options: { fontSize: 18, fontFace: "Georgia", color: C.lightTeal, bold: true } },
    { text: " (HAM10000)  \u2192  ", options: { fontSize: 12, color: C.midGray } },
    { text: "0.905", options: { fontSize: 18, fontFace: "Georgia", color: C.lightTeal, bold: true } },
    { text: " (ISIC 2019)  \u2014  comparable performance", options: { fontSize: 12, color: C.white } },
  ], { x: 0.7, y: 1.05, w: 8.6, h: 0.6, fontFace: "Calibri", valign: "middle", margin: 0 });

  s8.addImage({ path: img("deep_features_tsne.svg"), x: 0.5, y: 1.85, w: 2.5, h: 2.0 });
  s8.addText("Fig. 11: t-SNE of deep features", {
    x: 0.5, y: 3.85, w: 2.5, h: 0.18, fontSize: 7, fontFace: "Calibri", color: C.midGray, italic: true, align: "center", margin: 0
  });

  s8.addImage({ path: img("probability_shift.svg"), x: 3.3, y: 1.85, w: 3.2, h: 1.13 });
  s8.addText("Fig. 12: PSI & JSD of predicted probabilities", {
    x: 3.3, y: 2.98, w: 3.2, h: 0.18, fontSize: 7, fontFace: "Calibri", color: C.midGray, italic: true, align: "center", margin: 0
  });

  s8.addShape(pres.shapes.RECTANGLE, { x: 3.3, y: 3.3, w: 3.2, h: 1.0, fill: { color: C.white }, shadow: makeShadow() });
  s8.addShape(pres.shapes.RECTANGLE, { x: 3.3, y: 3.3, w: 0.07, h: 1.0, fill: { color: C.teal } });
  s8.addText("Per-Class Shift Analysis", {
    x: 3.55, y: 3.35, w: 2.7, h: 0.22, fontSize: 11, fontFace: "Georgia", color: C.darkText, bold: true, margin: 0
  });
  s8.addText([
    { text: "vasc (+0.136), df (+0.370): improve on ISIC", options: { bullet: true, breakLine: true, fontSize: 10, color: C.green } },
    { text: "bcc (\u20130.194), nv (\u20130.193): degrade on ISIC", options: { bullet: true, breakLine: true, fontSize: 10, color: C.coral } },
    { text: "Scanner/acquisition differences likely cause", options: { bullet: true, fontSize: 10, color: C.bodyText } },
  ], { x: 3.55, y: 3.6, w: 2.7, h: 0.6, fontFace: "Calibri", valign: "top", paraSpaceAfter: 2, margin: 0 });

  s8.addShape(pres.shapes.RECTANGLE, { x: 6.8, y: 1.85, w: 2.8, h: 2.45, fill: { color: C.white }, shadow: makeShadow() });
  s8.addShape(pres.shapes.RECTANGLE, { x: 6.8, y: 1.85, w: 0.07, h: 2.45, fill: { color: C.green } });
  s8.addText("Calibration", {
    x: 7.05, y: 1.92, w: 2.3, h: 0.28,
    fontSize: 14, fontFace: "Georgia", color: C.darkText, bold: true, margin: 0
  });
  s8.addText("Expected Calibration Error (ECE)", {
    x: 7.05, y: 2.25, w: 2.3, h: 0.22,
    fontSize: 10, fontFace: "Calibri", color: C.midGray, align: "center", margin: 0
  });
  s8.addText("0.170 \u2192 0.021", {
    x: 7.05, y: 2.55, w: 2.3, h: 0.45,
    fontSize: 22, fontFace: "Georgia", color: C.green, bold: true, align: "center", margin: 0
  });
  s8.addText([
    { text: "Temperature scaling (T = 1.8)", options: { breakLine: true, fontSize: 10, color: C.bodyText } },
    { text: "8\u00D7 improvement in calibration", options: { breakLine: true, fontSize: 10, color: C.teal, bold: true } },
    { text: "", options: { breakLine: true, fontSize: 5 } },
    { text: "Well-calibrated probabilities are", options: { breakLine: true, fontSize: 10, color: C.bodyText } },
    { text: "critical for clinical decision-making", options: { fontSize: 10, color: C.bodyText } },
  ], { x: 7.05, y: 3.05, w: 2.3, h: 1.1, fontFace: "Calibri", align: "center", valign: "top", paraSpaceAfter: 2, margin: 0 });

  addFooter(s8, pres, 8, TOTAL);


  // ============================================================
  // SLIDE 9: CONCLUSION & FUTURE WORK
  // ============================================================
  let s9 = pres.addSlide();
  s9.background = { color: C.offWhite };
  addHeader(s9, pres, icons.conclude, "Conclusion & Future Work");

  s9.addShape(pres.shapes.RECTANGLE, { x: 0.5, y: 1.1, w: 4.6, h: 3.9, fill: { color: C.white }, shadow: makeShadow() });
  s9.addShape(pres.shapes.RECTANGLE, { x: 0.5, y: 1.1, w: 0.07, h: 3.9, fill: { color: C.green } });
  s9.addText("Conclusions", {
    x: 0.75, y: 1.2, w: 4.1, h: 0.35,
    fontSize: 16, fontFace: "Georgia", color: C.darkText, bold: true, margin: 0
  });
  s9.addText([
    { text: "EfficientNet-B0 achieves strong discriminative power (AUC > 0.90) on 7-class task", options: { bullet: true, breakLine: true, fontSize: 12, color: C.bodyText } },
    { text: "XAI methods show partial agreement \u2014 no single method sufficient for clinical trust", options: { bullet: true, breakLine: true, fontSize: 12, color: C.bodyText } },
    { text: "Consensus maps aggregate methods for more reliable explanations", options: { bullet: true, breakLine: true, fontSize: 12, color: C.teal, bold: true } },
    { text: "External validation confirms generalizability (comparable AUC on ISIC 2019)", options: { bullet: true, breakLine: true, fontSize: 12, color: C.bodyText } },
    { text: "Temperature scaling: 8\u00D7 ECE reduction for calibrated probabilities", options: { bullet: true, fontSize: 12, color: C.bodyText } },
  ], { x: 0.75, y: 1.65, w: 4.1, h: 3.2, fontFace: "Calibri", valign: "top", paraSpaceAfter: 8, margin: 0 });

  s9.addShape(pres.shapes.RECTANGLE, { x: 5.4, y: 1.1, w: 4.2, h: 3.9, fill: { color: C.white }, shadow: makeShadow() });
  s9.addShape(pres.shapes.RECTANGLE, { x: 5.4, y: 1.1, w: 0.07, h: 3.9, fill: { color: C.gold } });
  s9.addText("Future Work", {
    x: 5.65, y: 1.2, w: 3.7, h: 0.35,
    fontSize: 16, fontFace: "Georgia", color: C.darkText, bold: true, margin: 0
  });
  s9.addText([
    { text: "Ensemble of backbones (ResNet, DenseNet, ViT)", options: { bullet: true, breakLine: true, fontSize: 12, color: C.bodyText } },
    { text: "Dermatologist user study for clinical XAI validation", options: { bullet: true, breakLine: true, fontSize: 12, color: C.bodyText } },
    { text: "Vision Transformers with attention-based interpretability", options: { bullet: true, breakLine: true, fontSize: 12, color: C.bodyText } },
    { text: "Larger external datasets & diverse skin tones", options: { bullet: true, breakLine: true, fontSize: 12, color: C.bodyText } },
    { text: "SHAP DeepExplainer as additional XAI method", options: { bullet: true, fontSize: 12, color: C.bodyText } },
  ], { x: 5.65, y: 1.65, w: 3.7, h: 3.2, fontFace: "Calibri", valign: "top", paraSpaceAfter: 8, margin: 0 });

  addFooter(s9, pres, 9, TOTAL);


  // ============================================================
  // SLIDE 10: REFERENCES + THANK YOU
  // ============================================================
  let s10 = pres.addSlide();
  s10.background = { color: C.dark };
  s10.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 10, h: 0.05, fill: { color: C.teal } });

  s10.addImage({ data: icons.ref, x: 0.5, y: 0.3, w: 0.38, h: 0.38 });
  s10.addText("References", {
    x: 1.0, y: 0.2, w: 4, h: 0.55,
    fontSize: 22, fontFace: "Georgia", color: C.white, bold: true, margin: 0
  });

  const refs = [
    "[1] Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset. Scientific Data, 5, 180161.",
    "[2] Codella, N. C. F., et al. (2019). Skin lesion analysis toward melanoma detection. ISIC Challenge.",
    "[3] Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for CNNs. ICML.",
    "[4] Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks. ICCV.",
    "[5] Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic attribution for deep networks. ICML.",
    "[6] Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). LIME: Explaining predictions. KDD.",
    "[7] Adebayo, J., et al. (2018). Sanity checks for saliency maps. NeurIPS.",
    "[8] Lin, T.-Y., et al. (2017). Focal loss for dense object detection. ICCV.",
  ];

  s10.addText(
    refs.map((ref, idx) => ({
      text: ref,
      options: { breakLine: idx < refs.length - 1, fontSize: 10, color: C.midGray }
    })),
    { x: 0.7, y: 0.9, w: 8.6, h: 3.0, fontFace: "Calibri", valign: "top", paraSpaceAfter: 5, margin: 0 }
  );

  s10.addShape(pres.shapes.RECTANGLE, { x: 0.7, y: 4.15, w: 3.0, h: 0.04, fill: { color: C.teal } });
  s10.addText("Thank You!", {
    x: 0.7, y: 4.35, w: 3, h: 0.45,
    fontSize: 22, fontFace: "Georgia", color: C.lightTeal, bold: true, margin: 0
  });
  s10.addText("Questions & Discussion", {
    x: 0.7, y: 4.8, w: 3, h: 0.3,
    fontSize: 14, fontFace: "Calibri", color: C.midGray, italic: true, margin: 0
  });

  s10.addShape(pres.shapes.RECTANGLE, { x: 0, y: 5.575, w: 10, h: 0.05, fill: { color: C.teal } });
  s10.addText("10 / 10", { x: 8.5, y: 5.35, w: 1, h: 0.225, fontSize: 9, fontFace: "Calibri", color: C.midGray, align: "right", valign: "middle", margin: 0 });

  // ============================================================
  await pres.writeFile({ fileName: path.join("C:", "Claude", "424_Project", "presentation.pptx") });
  console.log("Presentation saved!");
}

main().catch(err => { console.error(err); process.exit(1); });

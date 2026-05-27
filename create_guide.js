const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
        Header, Footer, AlignmentType, LevelFormat, HeadingLevel,
        BorderStyle, WidthType, ShadingType, PageNumber, PageBreak } = require("docx");

// Colors
const TEAL = "0E7C86";
const DARK = "1A202C";
const GRAY = "6B7280";
const LIGHT_BG = "F0F7FA";
const ACCENT = "E76F51";

const border = { style: BorderStyle.SINGLE, size: 1, color: "CCCCCC" };
const borders = { top: border, bottom: border, left: border, right: border };
const noBorder = { style: BorderStyle.NONE, size: 0 };
const noBorders = { top: noBorder, bottom: noBorder, left: noBorder, right: noBorder };

const W = 9360; // content width in DXA (US Letter with 1" margins)

function heading1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    spacing: { before: 360, after: 200 },
    children: [new TextRun({ text, bold: true, size: 36, font: "Georgia", color: TEAL })]
  });
}
function heading2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    spacing: { before: 300, after: 160 },
    children: [new TextRun({ text, bold: true, size: 28, font: "Georgia", color: DARK })]
  });
}
function heading3(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_3,
    spacing: { before: 240, after: 120 },
    children: [new TextRun({ text, bold: true, size: 24, font: "Arial", color: TEAL })]
  });
}
function para(text, opts = {}) {
  return new Paragraph({
    spacing: { after: opts.afterSpacing || 120 },
    alignment: opts.align || AlignmentType.LEFT,
    children: [new TextRun({ text, size: opts.size || 22, font: "Arial", color: opts.color || DARK, bold: opts.bold, italic: opts.italic })]
  });
}
function richPara(runs, opts = {}) {
  return new Paragraph({
    spacing: { after: opts.afterSpacing || 120 },
    alignment: opts.align || AlignmentType.LEFT,
    children: runs.map(r => new TextRun({ size: 22, font: "Arial", color: DARK, ...r }))
  });
}
function bullet(text, opts = {}) {
  return new Paragraph({
    numbering: { reference: "bullets", level: opts.level || 0 },
    spacing: { after: 80 },
    children: [new TextRun({ text, size: 22, font: "Arial", color: DARK, bold: opts.bold, italic: opts.italic })]
  });
}
function richBullet(runs, opts = {}) {
  return new Paragraph({
    numbering: { reference: "bullets", level: opts.level || 0 },
    spacing: { after: 80 },
    children: runs.map(r => new TextRun({ size: 22, font: "Arial", color: DARK, ...r }))
  });
}
function emptyLine() {
  return new Paragraph({ spacing: { after: 60 }, children: [] });
}
function divider() {
  return new Paragraph({
    spacing: { before: 200, after: 200 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: TEAL, space: 1 } },
    children: []
  });
}
function tipBox(title, text) {
  // Use a table with colored left border as a callout box
  return new Table({
    width: { size: W, type: WidthType.DXA },
    columnWidths: [80, W - 80],
    rows: [new TableRow({
      children: [
        new TableCell({
          width: { size: 80, type: WidthType.DXA },
          borders: noBorders,
          shading: { fill: TEAL, type: ShadingType.CLEAR },
          children: [new Paragraph({ children: [] })]
        }),
        new TableCell({
          width: { size: W - 80, type: WidthType.DXA },
          borders: noBorders,
          shading: { fill: LIGHT_BG, type: ShadingType.CLEAR },
          margins: { top: 100, bottom: 100, left: 160, right: 160 },
          children: [
            new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: title, bold: true, size: 22, font: "Arial", color: TEAL })] }),
            new Paragraph({ children: [new TextRun({ text, size: 20, font: "Arial", color: DARK })] }),
          ]
        }),
      ]
    })]
  });
}

function makeTable(headers, rows) {
  const colCount = headers.length;
  const colW = Math.floor(W / colCount);
  const colWidths = headers.map(() => colW);
  // Adjust last column to match total
  colWidths[colWidths.length - 1] = W - colW * (colCount - 1);

  const headerRow = new TableRow({
    children: headers.map((h, i) => new TableCell({
      width: { size: colWidths[i], type: WidthType.DXA },
      borders, shading: { fill: TEAL, type: ShadingType.CLEAR },
      margins: { top: 60, bottom: 60, left: 100, right: 100 },
      children: [new Paragraph({ children: [new TextRun({ text: h, bold: true, size: 20, font: "Arial", color: "FFFFFF" })] })]
    }))
  });

  const dataRows = rows.map((row, ri) => new TableRow({
    children: row.map((cell, ci) => new TableCell({
      width: { size: colWidths[ci], type: WidthType.DXA },
      borders, shading: { fill: ri % 2 === 0 ? "FFFFFF" : "F5F5F5", type: ShadingType.CLEAR },
      margins: { top: 40, bottom: 40, left: 100, right: 100 },
      children: [new Paragraph({ children: [new TextRun({ text: String(cell), size: 20, font: "Arial", color: DARK })] })]
    }))
  }));

  return new Table({
    width: { size: W, type: WidthType.DXA },
    columnWidths: colWidths,
    rows: [headerRow, ...dataRows]
  });
}

async function main() {
  const children = [];

  // ============================================================
  // TITLE PAGE
  // ============================================================
  children.push(emptyLine(), emptyLine(), emptyLine());
  children.push(new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 100 },
    children: [new TextRun({ text: "PRESENTATION GUIDE", size: 48, font: "Georgia", bold: true, color: TEAL })]
  }));
  children.push(new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 60 },
    children: [new TextRun({ text: "Multi-class Skin Lesion Pattern Recognition", size: 36, font: "Georgia", color: DARK })]
  }));
  children.push(new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 300 },
    children: [new TextRun({ text: "with Comparative Explainable AI", size: 30, font: "Georgia", italic: true, color: TEAL })]
  }));
  children.push(new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 60 },
    children: [new TextRun({ text: "CSE 424 \u2014 Pattern Recognition  |  Spring 2026", size: 22, font: "Arial", color: GRAY })]
  }));
  children.push(emptyLine());
  children.push(new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 40 },
    children: [new TextRun({ text: "Speaker 1: MD Mostofa Shahriar Sajib Sharker (ID: 22201213)", size: 22, font: "Arial", color: DARK })]
  }));
  children.push(new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 200 },
    children: [new TextRun({ text: "Speaker 2: Mohima Rahman (ID: 22299371)", size: 22, font: "Arial", color: DARK })]
  }));
  children.push(divider());
  children.push(new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 40 },
    children: [new TextRun({ text: "This guide contains everything you need to deliver a confident, knowledgeable 5\u20137 minute presentation.", size: 20, font: "Arial", italic: true, color: GRAY })]
  }));
  children.push(new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Read it end-to-end. Every concept is explained from scratch.", size: 20, font: "Arial", italic: true, color: GRAY })]
  }));

  // ============================================================
  // SPEAKER SPLIT
  // ============================================================
  children.push(new Paragraph({ children: [new PageBreak()] }));
  children.push(heading1("How to Split the Presentation Between Two Speakers"));

  children.push(para("The presentation is 10 slides, designed for 5\u20137 minutes total. Here is the recommended split:"));
  children.push(emptyLine());

  children.push(heading2("Speaker 1 \u2014 MD Mostofa Shahriar Sajib Sharker"));
  children.push(richPara([
    { text: "Slides 1\u20135 ", bold: true },
    { text: "(Title, Motivation, Objectives, Dataset & EDA, Methodology)" },
  ]));
  children.push(richPara([
    { text: "Estimated time: ", bold: true },
    { text: "2.5\u20133.5 minutes" },
  ]));
  children.push(para("You cover the problem setup: why this matters, what we set out to do, what data we used, and how the model works. This is the storytelling half \u2014 build the audience\u2019s understanding step by step."));
  children.push(emptyLine());

  children.push(heading2("Speaker 2 \u2014 Mohima Rahman"));
  children.push(richPara([
    { text: "Slides 6\u201310 ", bold: true },
    { text: "(Results, XAI Analysis, Robustness, Conclusion, References)" },
  ]));
  children.push(richPara([
    { text: "Estimated time: ", bold: true },
    { text: "2.5\u20133.5 minutes" },
  ]));
  children.push(para("You cover the findings: how well the model performed, what the XAI analysis revealed, how robust it is, and what it all means. This is the results-and-impact half."));
  children.push(emptyLine());

  children.push(tipBox("TRANSITION TIP",
    "Speaker 1 ends Slide 5 by saying something like: \u201CNow that we\u2019ve covered our methodology, [Speaker 2] will walk you through our results and findings.\u201D Speaker 2 then picks up seamlessly at Slide 6."));

  children.push(emptyLine());
  children.push(heading2("Timing Breakdown Per Slide"));
  children.push(makeTable(
    ["Slide", "Speaker", "Topic", "Target Time"],
    [
      ["1", "Speaker 1", "Title (just introduce yourselves)", "15\u201320 sec"],
      ["2", "Speaker 1", "Introduction & Motivation", "30\u201340 sec"],
      ["3", "Speaker 1", "Research Objectives", "25\u201330 sec"],
      ["4", "Speaker 1", "Dataset & EDA", "35\u201345 sec"],
      ["5", "Speaker 1", "Methodology", "40\u201350 sec"],
      ["6", "Speaker 2", "Classification Results", "40\u201350 sec"],
      ["7", "Speaker 2", "Comparative XAI Analysis", "40\u201350 sec"],
      ["8", "Speaker 2", "Robustness & Generalization", "35\u201340 sec"],
      ["9", "Speaker 2", "Conclusion & Future Work", "30\u201335 sec"],
      ["10", "Speaker 2", "References / Thank You", "10\u201315 sec"],
    ]
  ));

  // ============================================================
  // BACKGROUND CRASH COURSE
  // ============================================================
  children.push(new Paragraph({ children: [new PageBreak()] }));
  children.push(heading1("Part A: Background Knowledge (Know This Cold)"));
  children.push(para("Before going slide-by-slide, you need to understand the core concepts. A panelist may ask \u201Cwhy EfficientNet?\u201D or \u201Cwhat is LIME?\u201D and you need to answer confidently. This section teaches you everything from scratch."));

  // --- SKIN LESIONS ---
  children.push(heading2("A1. Skin Lesions and Why This Matters"));
  children.push(para("Skin cancer is the single most common form of cancer worldwide. In the United States alone, over 5 million cases are diagnosed every year. The key to survival is early detection \u2014 when caught early, the 5-year survival rate for melanoma exceeds 95%. But when caught late, it drops below 20%."));
  children.push(para("Dermatologists use a tool called a dermatoscope (a specialized magnifying lens with polarized light) to examine skin lesions. The images captured are called dermoscopic images. Our dataset consists entirely of these dermoscopic images."));
  children.push(para("Our project classifies lesions into 7 categories:"));
  children.push(makeTable(
    ["Abbreviation", "Full Name", "What It Is", "Severity"],
    [
      ["akiec", "Actinic Keratoses", "Pre-cancerous scaly patches from sun damage", "Pre-malignant"],
      ["bcc", "Basal Cell Carcinoma", "Most common skin cancer, slow growing", "Malignant"],
      ["bkl", "Benign Keratosis", "Non-cancerous growths (seborrheic keratosis, etc.)", "Benign"],
      ["df", "Dermatofibroma", "Harmless firm bumps, usually on legs", "Benign"],
      ["mel", "Melanoma", "Most dangerous skin cancer, can metastasize", "Malignant"],
      ["nv", "Melanocytic Nevi", "Common moles \u2014 the most frequent class", "Benign"],
      ["vasc", "Vascular Lesions", "Blood vessel growths (angiomas, etc.)", "Benign"],
    ]
  ));
  children.push(emptyLine());
  children.push(tipBox("KEY POINT FOR Q&A",
    "If asked \u201Cwhy 7 classes?\u201D \u2014 answer: These are the 7 clinically established diagnostic categories in the HAM10000 dataset, published by Tschandl et al. (2018) in Nature Scientific Data. They represent the most common dermoscopic diagnoses encountered in clinical practice."));

  // --- TRANSFER LEARNING ---
  children.push(heading2("A2. Transfer Learning \u2014 What It Is and Why We Use It"));
  children.push(para("Transfer learning means taking a neural network that was already trained on a large dataset (like ImageNet, which has 14 million images across 1,000 categories) and repurposing it for a new, smaller task."));
  children.push(para("Think of it like this: a student who has already learned to recognize thousands of objects (cars, dogs, buildings) already understands edges, textures, shapes, and colors. Now you just need to teach them the specific differences between 7 types of skin lesions. They learn much faster than starting from zero."));
  children.push(para("In our project:"));
  children.push(bullet("We take EfficientNet-B0 pre-trained on ImageNet (already knows general visual features)"));
  children.push(bullet("We freeze/fine-tune its feature extraction layers"));
  children.push(bullet("We replace the final classification head with our custom 7-class classifier"));
  children.push(bullet("We train only the new head (and fine-tune the backbone) on our 10,015 dermoscopic images"));

  // --- EFFICIENTNET ---
  children.push(heading2("A3. EfficientNet-B0 \u2014 Our Backbone Model"));
  children.push(para("EfficientNet is a family of neural networks designed by Google Brain researchers (Tan & Le, 2019). The key innovation is compound scaling \u2014 instead of just making a network deeper or wider, EfficientNet scales depth, width, and resolution together in a balanced way."));
  children.push(heading3("Why EfficientNet-B0 specifically?"));
  children.push(bullet("It has only 4,340,355 parameters \u2014 small enough to train on limited data without overfitting"));
  children.push(bullet("It achieves accuracy comparable to much larger models (like ResNet-152 which has 60M parameters)"));
  children.push(bullet("B0 is the smallest in the family (B0 to B7), perfect for our dataset size of ~10,000 images"));
  children.push(bullet("It uses Mobile Inverted Bottleneck blocks (MBConv) which are computationally efficient"));

  children.push(heading3("Our Model Architecture (Exact Details)"));
  children.push(para("Here is exactly what our model looks like, layer by layer:"));
  children.push(makeTable(
    ["Layer", "Details", "Purpose"],
    [
      ["1. Input", "224 \u00D7 224 \u00D7 3 (RGB image)", "Standard ImageNet input size"],
      ["2. EfficientNet-B0 Backbone", "Pre-trained on ImageNet, outputs 1,280-dim feature vector", "Extracts visual features (edges, textures, patterns)"],
      ["3. BatchNorm1d(1280)", "Normalizes the 1,280 features", "Stabilizes training, prevents internal covariate shift"],
      ["4. Dropout(0.3)", "Randomly zeros 30% of neurons during training", "Prevents overfitting"],
      ["5. Linear(1280 \u2192 256)", "Fully connected layer reducing dimensions", "Learns task-specific combinations of features"],
      ["6. ReLU", "Activation: max(0, x)", "Adds non-linearity"],
      ["7. BatchNorm1d(256)", "Normalizes the 256 features", "Stabilizes the second layer"],
      ["8. Dropout(0.15)", "Zeros 15% of neurons", "Light regularization"],
      ["9. Linear(256 \u2192 7)", "Final layer: 7 output neurons", "One score per class"],
      ["10. Softmax", "Converts scores to probabilities (sum to 1.0)", "Gives confidence for each class"],
    ]
  ));
  children.push(emptyLine());
  children.push(tipBox("IF ASKED: \u201CWhy not a larger model like ResNet-50?\u201D",
    "EfficientNet-B0 achieves similar or better accuracy with 8\u00D7 fewer parameters. With only ~10,000 training images, a larger model would overfit (memorize training data instead of learning general patterns). B0 gives us the best accuracy-to-parameter ratio for our dataset size."));

  // --- TRAINING STRATEGY ---
  children.push(heading2("A4. How We Trained the Model"));

  children.push(heading3("Class Imbalance Problem"));
  children.push(para("Our dataset is severely imbalanced. The class \u201Cnv\u201D (moles) has 6,705 images, while \u201Cdf\u201D (dermatofibroma) has only 115 \u2014 a ratio of 58:1. Without handling this, the model would just predict \u201Cnv\u201D for everything and get ~67% accuracy while completely failing on rare classes."));
  children.push(para("We used THREE strategies together to combat this:"));

  children.push(richBullet([{ text: "1. WeightedRandomSampler: ", bold: true }, { text: "During each training epoch, instead of showing all images equally, we oversample rare classes. An image of \u201Cdf\u201D gets picked ~58\u00D7 more often than an image of \u201Cnv.\u201D This ensures the model sees roughly equal numbers of each class per epoch." }]));
  children.push(richBullet([{ text: "2. Class-weighted loss: ", bold: true }, { text: "We compute weights inversely proportional to class frequency: weight = total_samples / (num_classes \u00D7 class_count). So misclassifying a rare class (like df) costs the model much more than misclassifying a common class (like nv)." }]));
  children.push(richBullet([{ text: "3. Focal Loss (\u03B3=2.0): ", bold: true }, { text: "Normal cross-entropy loss treats all predictions equally. Focal loss adds a factor of (1\u2013p_t)^\u03B3 that down-weights easy examples (high confidence correct predictions) and focuses training on hard, misclassified examples. With \u03B3=2, if the model is 90% confident and correct, the loss is reduced to just 1% of its normal value. This forces the model to focus on the difficult, ambiguous cases." }]));

  children.push(heading3("Cross-Validation"));
  children.push(para("We used 3-fold Stratified Group K-Fold cross-validation:"));
  children.push(richBullet([{ text: "Stratified: ", bold: true }, { text: "Each fold maintains the same class proportions as the full dataset" }]));
  children.push(richBullet([{ text: "Group: ", bold: true }, { text: "All images from the same lesion (lesion_id) stay in the same fold. This prevents data leakage \u2014 if two photos of the same mole are in both train and test, the model might just memorize that specific mole rather than learning general patterns" }]));
  children.push(richBullet([{ text: "3-fold: ", bold: true }, { text: "We train 3 separate models, each using 2/3 of data for training and 1/3 for validation. The reported score is the average across all 3 folds" }]));
  children.push(para("Our CV results: Fold 1 F1=0.528, Fold 2 F1=0.553, Fold 3 F1=0.525. Mean: 0.535 \u00B1 0.013"));

  children.push(heading3("Training Hyperparameters"));
  children.push(makeTable(
    ["Parameter", "Value", "What It Means"],
    [
      ["Learning Rate", "1e-4 (0.0001)", "How big each weight update step is. Small = stable but slow learning"],
      ["Optimizer", "AdamW", "Adam with decoupled weight decay \u2014 state-of-the-art for fine-tuning"],
      ["Weight Decay", "1e-4", "L2 regularization that shrinks weights, preventing overfitting"],
      ["Batch Size", "32 (GPU) / 16 (CPU)", "Number of images processed together before one weight update"],
      ["Max Epochs", "20 (GPU) / 12 (CPU)", "Maximum number of full passes through the training data"],
      ["Early Stopping", "Patience = 5", "If validation F1 doesn\u2019t improve for 5 consecutive epochs, stop training"],
      ["LR Schedule", "Cosine Annealing", "Gradually decreases LR from 1e-4 to 1e-6 following a cosine curve"],
      ["Gradient Clipping", "Max norm = 1.0", "Prevents exploding gradients by capping gradient magnitude"],
    ]
  ));

  children.push(heading3("Data Augmentation"));
  children.push(para("Augmentation artificially expands the training set by applying random transformations to images. This teaches the model to be invariant to things like orientation or lighting \u2014 a mole rotated 90\u00B0 is still a mole."));
  children.push(makeTable(
    ["Augmentation", "Parameters", "Why"],
    [
      ["Horizontal Flip", "50% probability", "Lesions can appear on either side"],
      ["Vertical Flip", "50% probability", "Dermoscopic images have no fixed orientation"],
      ["Random Rotate 90\u00B0", "50% probability", "Same reason \u2014 orientation doesn\u2019t matter"],
      ["ShiftScaleRotate", "Shift 10%, Scale 15%, Rotate 30\u00B0", "Simulates different framing and distances"],
      ["Brightness/Contrast", "\u00B120%", "Simulates different lighting conditions"],
      ["Hue/Saturation", "Hue \u00B110, Sat \u00B120, Val \u00B120", "Simulates color variations across cameras"],
      ["CoarseDropout", "1\u20138 holes, 7\u201314px each", "Forces model to use distributed features, not just one spot"],
    ]
  ));

  // --- METRICS ---
  children.push(new Paragraph({ children: [new PageBreak()] }));
  children.push(heading2("A5. Understanding the Metrics"));
  children.push(para("You MUST be able to explain every metric on Slide 6. Here is what each one means:"));

  children.push(heading3("Accuracy"));
  children.push(para("Simple: (correct predictions) / (total predictions). Our accuracy is 0.542 on HAM10000. This seems low, but with 7 classes and 58:1 imbalance, a model predicting only \u201Cnv\u201D would get ~67% accuracy while being clinically useless. Accuracy is misleading here."));

  children.push(heading3("Balanced Accuracy"));
  children.push(para("Average of per-class recall (sensitivity). Treats all 7 classes equally regardless of size. Our balanced accuracy of 0.649 means the model correctly identifies about 65% of cases across all classes on average \u2014 much more meaningful than raw accuracy."));

  children.push(heading3("Macro F1-Score"));
  children.push(para("F1 = 2 \u00D7 (precision \u00D7 recall) / (precision + recall). Macro F1 computes F1 for each class separately, then averages them. It\u2019s the single best metric for imbalanced classification. Our value: 0.532 (HAM10000), 0.579 (ISIC 2019)."));

  children.push(heading3("ROC-AUC (Area Under the ROC Curve)"));
  children.push(para("This is our strongest metric: 0.904 (HAM10000) and 0.905 (ISIC 2019). ROC-AUC measures how well the model ranks predictions \u2014 specifically, the probability that a randomly chosen positive example gets a higher predicted probability than a randomly chosen negative example. A perfect model scores 1.0; random guessing scores 0.5. Our 0.90+ means the model has excellent discriminative ability."));
  children.push(richPara([{ text: "Key insight: ", bold: true }, { text: "High AUC with moderate accuracy means the model\u2019s probability estimates are good (it can rank lesions correctly) but the decision boundary (threshold for each class) isn\u2019t optimal. This is common in heavily imbalanced settings." }]));

  children.push(heading3("Confidence Intervals (Bootstrap)"));
  children.push(para("We ran 1,000 bootstrap iterations (randomly resample the test set with replacement, compute metrics each time) to get 95% confidence intervals. This tells us the range in which the true metric likely falls:"));
  children.push(bullet("Macro F1: [0.485, 0.573] \u2014 we\u2019re 95% confident the true F1 is in this range"));
  children.push(bullet("Balanced Accuracy: [0.599, 0.701]"));

  // --- XAI METHODS ---
  children.push(new Paragraph({ children: [new PageBreak()] }));
  children.push(heading2("A6. Explainable AI (XAI) Methods \u2014 The Core Novelty"));
  children.push(para("This is the most important section. Our project\u2019s main contribution is comparing 5 different XAI methods on the same model. You must understand what each method does."));
  children.push(para("All XAI methods answer the same question: \u201CWhich pixels in this image were most important for the model\u2019s prediction?\u201D They produce a heatmap where bright areas = important, dark areas = unimportant."));
  children.push(emptyLine());

  children.push(heading3("Method 1: Grad-CAM++ (Gradient-weighted Class Activation Mapping)"));
  children.push(richBullet([{ text: "Type: ", bold: true }, { text: "CAM-based (uses the last convolutional layer)" }]));
  children.push(richBullet([{ text: "How it works: ", bold: true }, { text: "Looks at the gradients flowing into the last convolutional layer of EfficientNet. Each feature map in that layer detects some pattern (edges, circles, color blobs). Grad-CAM++ weights each feature map by how important it is for the predicted class, then combines them into a heatmap." }]));
  children.push(richBullet([{ text: "Resolution: ", bold: true }, { text: "Coarse (7\u00D77 for EfficientNet-B0), upsampled to 224\u00D7224. Shows regions, not individual pixels." }]));
  children.push(richBullet([{ text: "Strength: ", bold: true }, { text: "Fast, reliable, produces clean localized heatmaps. The most widely used XAI method in medical imaging." }]));

  children.push(heading3("Method 2: Integrated Gradients"));
  children.push(richBullet([{ text: "Type: ", bold: true }, { text: "Attribution method (pixel-level)" }]));
  children.push(richBullet([{ text: "How it works: ", bold: true }, { text: "Compares the input image to a baseline (a black image). It creates a path of 30 intermediate images interpolating between black and the real image, computes gradients at each step, and averages them. This gives each pixel an importance score." }]));
  children.push(richBullet([{ text: "Mathematical property: ", bold: true }, { text: "Satisfies \u201Ccompleteness\u201D \u2014 the sum of all pixel attributions equals the difference between the model\u2019s output for the image and the baseline. This is a formal guarantee that other methods lack." }]));
  children.push(richBullet([{ text: "Strength: ", bold: true }, { text: "Pixel-level detail, theoretically grounded. Shows fine-grained patterns." }]));

  children.push(heading3("Method 3: Guided Backpropagation"));
  children.push(richBullet([{ text: "Type: ", bold: true }, { text: "Gradient-based (modified backpropagation)" }]));
  children.push(richBullet([{ text: "How it works: ", bold: true }, { text: "During backpropagation, normal gradients can be positive or negative. Guided Backprop only passes through positive gradients at ReLU layers (both the gradient and the activation must be positive). This filters out noise and highlights features that positively contribute to the prediction." }]));
  children.push(richBullet([{ text: "Strength: ", bold: true }, { text: "Very sharp, high-resolution visualizations that look like edge detectors. Shows fine structural details." }]));

  children.push(heading3("Method 4: SmoothGrad"));
  children.push(richBullet([{ text: "Type: ", bold: true }, { text: "Gradient-based (noise-averaged)" }]));
  children.push(richBullet([{ text: "How it works: ", bold: true }, { text: "Raw gradient maps (saliency maps) are very noisy. SmoothGrad fixes this by adding small random noise to the input image 10 times, computing the gradient each time, and averaging all 10 gradient maps. The noise cancels out, leaving only the consistently important pixels." }]));
  children.push(richBullet([{ text: "Parameters: ", bold: true }, { text: "10 samples, noise standard deviation = 0.1 (10% of input range)." }]));
  children.push(richBullet([{ text: "Strength: ", bold: true }, { text: "Cleaner than raw gradients, computationally cheap." }]));

  children.push(heading3("Method 5: LIME (Local Interpretable Model-agnostic Explanations)"));
  children.push(richBullet([{ text: "Type: ", bold: true }, { text: "Perturbation-based (model-agnostic)" }]));
  children.push(richBullet([{ text: "How it works: ", bold: true }, { text: "Completely different from the other 4 methods. LIME treats the model as a black box. It: (1) Divides the image into superpixels (regions of similar color), (2) Creates 300 perturbed versions by randomly hiding/showing superpixels, (3) Gets the model\u2019s prediction for each perturbed version, (4) Fits a simple linear model to learn which superpixels matter most." }]));
  children.push(richBullet([{ text: "Strength: ", bold: true }, { text: "Model-agnostic (works on any model, not just neural networks), produces region-level explanations." }]));
  children.push(richBullet([{ text: "Weakness: ", bold: true }, { text: "Stochastic (different runs may give different results), slower, and our results show it diverges most from the other methods." }]));

  children.push(emptyLine());
  children.push(tipBox("CRITICAL FINDING FOR YOUR PRESENTATION",
    "The 4 gradient-based methods (Grad-CAM++, Integrated Gradients, Guided Backprop, SmoothGrad) agree more with each other than any of them agree with LIME. The highest correlation is between Grad-CAM++ and SmoothGrad (Pearson = 0.54). LIME has the lowest agreement with all others (Pearson 0.13\u20130.33). This means gradient methods share a common basis (they all use the model\u2019s internal gradients), while LIME takes a fundamentally different approach."));

  // --- SANITY CHECKS ---
  children.push(heading3("Sanity Checks (Adebayo et al., 2018)"));
  children.push(para("A famous NeurIPS 2018 paper showed that some XAI methods produce heatmaps that look similar even when the model\u2019s weights are completely randomized. If a method passes the sanity check, it means its explanations genuinely depend on the trained model, not just the image structure."));
  children.push(para("We tested by comparing Grad-CAM++ heatmaps from our trained model vs. a randomly initialized model. The correlation was low (< 0.5), confirming our explanations are model-dependent. This is a PASS."));

  // --- ROBUSTNESS ---
  children.push(heading2("A7. Robustness & Generalization Concepts"));

  children.push(heading3("Population Stability Index (PSI)"));
  children.push(para("PSI measures how much a feature distribution has shifted between two datasets. PSI < 0.1 = no significant shift, 0.1\u20130.2 = moderate shift, > 0.2 = significant shift. We compute PSI between HAM10000 and ISIC 2019 features to quantify distribution shift."));

  children.push(heading3("Jensen-Shannon Divergence (JSD)"));
  children.push(para("JSD measures the similarity between two probability distributions. It ranges from 0 (identical) to 1 (completely different). Unlike KL divergence, JSD is symmetric: JSD(P||Q) = JSD(Q||P). We use it alongside PSI for a more complete picture."));

  children.push(heading3("Temperature Scaling / Calibration"));
  children.push(para("Modern neural networks are often overconfident \u2014 they might predict 95% confidence when they\u2019re only right 70% of the time. Temperature scaling divides the model\u2019s logits (raw scores before softmax) by a temperature value T. Higher T = softer probabilities = less overconfident."));
  children.push(para("We found optimal T = 1.8, which reduced Expected Calibration Error (ECE) from 0.170 to 0.021 \u2014 an 8\u00D7 improvement. This means after calibration, when the model says 80% confidence, it\u2019s correct about 80% of the time."));

  // ============================================================
  // SLIDE BY SLIDE
  // ============================================================
  children.push(new Paragraph({ children: [new PageBreak()] }));
  children.push(heading1("Part B: Slide-by-Slide Speaking Guide"));
  children.push(para("For each slide, we give you: what to say (a script you can paraphrase), what\u2019s on the slide, and potential Q&A."));

  // --- SLIDE 1 ---
  children.push(divider());
  children.push(heading2("Slide 1: Title Slide"));
  children.push(richPara([{ text: "Speaker: ", bold: true }, { text: "Speaker 1 (Sajib)" }]));
  children.push(richPara([{ text: "Time: ", bold: true }, { text: "15\u201320 seconds" }]));
  children.push(richPara([{ text: "On the slide: ", bold: true, italic: true }, { text: "Title, subtitle, both names/IDs, class distribution chart, ROC curve preview." }]));
  children.push(emptyLine());
  children.push(heading3("What to Say"));
  children.push(para("\u201CGood [morning/afternoon]. We are Sajib and Mohima. Our project is on multi-class skin lesion pattern recognition with comparative explainable AI. We\u2019ll show how we built a deep learning classifier for 7 types of skin lesions and systematically compared five different explainability methods to understand what the model is actually learning.\u201D", { italic: true }));

  // --- SLIDE 2 ---
  children.push(divider());
  children.push(heading2("Slide 2: Introduction & Motivation"));
  children.push(richPara([{ text: "Speaker: ", bold: true }, { text: "Speaker 1 (Sajib)" }]));
  children.push(richPara([{ text: "Time: ", bold: true }, { text: "30\u201340 seconds" }]));
  children.push(richPara([{ text: "On the slide: ", bold: true, italic: true }, { text: "Two cards \u2014 \u201CThe Problem\u201D (left, coral accent) and \u201CResearch Gap\u201D (right, teal accent)." }]));
  children.push(emptyLine());
  children.push(heading3("What to Say"));
  children.push(para("\u201CSkin cancer is the most common cancer globally, with over 5 million cases annually in the US alone. Early detection is critical \u2014 it can push the 5-year survival rate above 95%. Deep learning applied to dermoscopic images has shown great promise, but these models are black boxes. Clinicians won\u2019t trust a model that says \u2018this is melanoma\u2019 without explaining why.\u201D", { italic: true }));
  children.push(para("\u201CMost existing studies apply only a single XAI method. There\u2019s no systematic comparison of whether different explanation methods agree or disagree. And very few studies validate their models on an external dataset they never trained on. That\u2019s exactly the gap we address.\u201D", { italic: true }));
  children.push(emptyLine());
  children.push(heading3("Potential Questions"));
  children.push(richBullet([{ text: "Q: Why is explainability important for medical AI? ", bold: true }, { text: "A: Regulatory bodies (FDA, EU AI Act) increasingly require explainability for clinical AI. A doctor can\u2019t justify a treatment decision based on \u201Cthe AI said so.\u201D They need to see that the model is looking at the right features \u2014 lesion borders, color patterns, texture \u2014 not artifacts like ruler markings or hair." }]));

  // --- SLIDE 3 ---
  children.push(divider());
  children.push(heading2("Slide 3: Research Objectives"));
  children.push(richPara([{ text: "Speaker: ", bold: true }, { text: "Speaker 1 (Sajib)" }]));
  children.push(richPara([{ text: "Time: ", bold: true }, { text: "25\u201330 seconds" }]));
  children.push(richPara([{ text: "On the slide: ", bold: true, italic: true }, { text: "Four numbered objective cards in a 2\u00D72 grid." }]));
  children.push(emptyLine());
  children.push(heading3("What to Say"));
  children.push(para("\u201COur work has four objectives. First, build a robust 7-class skin lesion classifier using EfficientNet-B0 with transfer learning. Second, systematically compare five XAI methods on the same trained model. Third, quantify how much these methods agree using Pearson correlation and Intersection over Union of their top-20% attributions. And fourth, validate generalization on ISIC 2019, a completely separate dataset the model never saw during training.\u201D", { italic: true }));

  // --- SLIDE 4 ---
  children.push(divider());
  children.push(heading2("Slide 4: Dataset & EDA"));
  children.push(richPara([{ text: "Speaker: ", bold: true }, { text: "Speaker 1 (Sajib)" }]));
  children.push(richPara([{ text: "Time: ", bold: true }, { text: "35\u201345 seconds" }]));
  children.push(richPara([{ text: "On the slide: ", bold: true, italic: true }, { text: "HAM10000 and ISIC 2019 info cards, Fig. 1 (class distribution), Fig. 2 (t-SNE), Fig. 3 (PSI/JSD), Fig. 4 (UMAP)." }]));
  children.push(emptyLine());
  children.push(heading3("What to Say"));
  children.push(para("\u201COur primary dataset is HAM10000, containing 10,015 dermoscopic images across 7 classes. As you can see in Figure 1, the dataset is severely imbalanced \u2014 melanocytic nevi has 58 times more images than dermatofibroma. We used patient-level splits using StratifiedGroupKFold to ensure no images of the same lesion appear in both training and testing sets.\u201D", { italic: true }));
  children.push(para("\u201CFor external validation, we use a stratified subset of 1,325 images from ISIC 2019, captured with different scanners at different institutions. Figures 2 and 4 show the t-SNE and UMAP projections of color and texture features, showing some natural clustering. Figure 3 shows the PSI and Jensen-Shannon Divergence between datasets, confirming there IS a distribution shift, which makes the external validation meaningful.\u201D", { italic: true }));
  children.push(emptyLine());
  children.push(heading3("Potential Questions"));
  children.push(richBullet([{ text: "Q: What is patient-level splitting? ", bold: true }, { text: "A: The HAM10000 dataset has multiple images of the same lesion (different angles/times). If one photo of a lesion is in training and another is in testing, the model might just memorize that specific lesion. Patient-level splitting ensures ALL images of a given lesion stay in the same split." }]));
  children.push(richBullet([{ text: "Q: What are t-SNE and UMAP? ", bold: true }, { text: "A: They are dimensionality reduction techniques that project high-dimensional data (our 37 color/texture features per image) down to 2D for visualization. If classes form distinct clusters in the plot, it means those features can separate the classes." }]));

  // --- SLIDE 5 ---
  children.push(divider());
  children.push(heading2("Slide 5: Methodology"));
  children.push(richPara([{ text: "Speaker: ", bold: true }, { text: "Speaker 1 (Sajib)" }]));
  children.push(richPara([{ text: "Time: ", bold: true }, { text: "40\u201350 seconds" }]));
  children.push(richPara([{ text: "On the slide: ", bold: true, italic: true }, { text: "Pipeline flow (Input \u2192 EfficientNet \u2192 FC layers \u2192 Softmax), Training Strategy card, Augmentation card, Fig. 5 (training curves), Key Parameters box." }]));
  children.push(emptyLine());
  children.push(heading3("What to Say"));
  children.push(para("\u201CFor our methodology, we use EfficientNet-B0 pre-trained on ImageNet as our backbone, with a custom classification head: batch normalization, dropout at 30%, a fully connected layer reducing to 256 dimensions, then a final 7-class output.\u201D", { italic: true }));
  children.push(para("\u201CTo handle the extreme class imbalance, we combine three strategies: Focal Loss with gamma=2 that focuses training on hard examples, class-weighted loss that penalizes errors on rare classes more heavily, and a WeightedRandomSampler that oversamples rare classes during training.\u201D", { italic: true }));
  children.push(para("\u201CWe apply aggressive augmentation \u2014 flips, rotations, brightness jitter, and CoarseDropout \u2014 to prevent overfitting. Figure 5 shows our training curves: the model converges well with early stopping.\u201D", { italic: true }));
  children.push(para("\u201CNow I\u2019ll hand over to [Speaker 2] to walk through our results.\u201D", { italic: true }));
  children.push(emptyLine());
  children.push(heading3("Potential Questions"));
  children.push(richBullet([{ text: "Q: What is Focal Loss? ", bold: true }, { text: "A: It\u2019s a modification of cross-entropy that down-weights easy, well-classified examples and focuses on hard ones. The gamma parameter (2.0) controls how aggressively it focuses. Originally designed by Lin et al. (2017) for object detection." }]));
  children.push(richBullet([{ text: "Q: Why not more folds? ", bold: true }, { text: "A: 3 folds was a balance between statistical reliability and computational cost. Each fold takes significant time for training + full XAI analysis. Our fold results were consistent (F1 range: 0.525\u20130.553), suggesting 3 folds is sufficient." }]));

  // --- SLIDE 6 ---
  children.push(new Paragraph({ children: [new PageBreak()] }));
  children.push(divider());
  children.push(heading2("Slide 6: Classification Results"));
  children.push(richPara([{ text: "Speaker: ", bold: true }, { text: "Speaker 2 (Mohima)" }]));
  children.push(richPara([{ text: "Time: ", bold: true }, { text: "40\u201350 seconds" }]));
  children.push(richPara([{ text: "On the slide: ", bold: true, italic: true }, { text: "Results table, highlight box (0.90+ AUC), confidence intervals, Fig. 6 (confusion matrix), Fig. 7 (ROC curves), Fig. 8 (generalization comparison)." }]));
  children.push(emptyLine());
  children.push(heading3("What to Say"));
  children.push(para("\u201CThank you. Let me walk through our results. Our model achieves a Macro AUC of 0.904 on HAM10000 and 0.905 on ISIC 2019, demonstrating strong discriminative ability that generalizes to unseen data. The balanced accuracy is 0.649 and macro F1 is 0.532.\u201D", { italic: true }));
  children.push(para("\u201CYou might wonder why accuracy is moderate despite high AUC. With 7 classes and 58:1 imbalance, even a well-performing model struggles with the decision boundary. But the AUC tells us the model\u2019s probability rankings are excellent \u2014 it can reliably distinguish between classes when properly thresholded.\u201D", { italic: true }));
  children.push(para("\u201CFigure 6 shows the normalized confusion matrix \u2014 bcc and vasc have the highest per-class performance. Figure 8 compares performance across both datasets. Notably, some classes like dermatofibroma and vascular lesions actually improve on ISIC 2019, while basal cell carcinoma and nevi degrade \u2014 likely due to different acquisition devices.\u201D", { italic: true }));
  children.push(emptyLine());
  children.push(heading3("Per-Class Results (Have These Ready for Q&A)"));
  children.push(makeTable(
    ["Class", "HAM F1", "ISIC F1", "Change", "Note"],
    [
      ["akiec", "0.412", "0.458", "+0.046", "Slight improvement"],
      ["bcc", "0.738", "0.544", "\u20130.194", "Biggest drop \u2014 scanner differences"],
      ["bkl", "0.506", "0.474", "\u20130.032", "Stable"],
      ["df", "0.356", "0.725", "+0.370", "Huge improvement on ISIC"],
      ["mel", "0.385", "0.585", "+0.200", "Significant improvement"],
      ["nv", "0.616", "0.423", "\u20130.193", "Drops \u2014 different nevi appearance"],
      ["vasc", "0.711", "0.847", "+0.136", "Best performing on ISIC"],
    ]
  ));

  // --- SLIDE 7 ---
  children.push(divider());
  children.push(heading2("Slide 7: Comparative XAI Analysis"));
  children.push(richPara([{ text: "Speaker: ", bold: true }, { text: "Speaker 2 (Mohima)" }]));
  children.push(richPara([{ text: "Time: ", bold: true }, { text: "40\u201350 seconds" }]));
  children.push(richPara([{ text: "On the slide: ", bold: true, italic: true }, { text: "Five method tags, Fig. 9 (XAI heatmap comparison), Fig. 10 (agreement matrices), Key Findings box." }]));
  children.push(emptyLine());
  children.push(heading3("What to Say"));
  children.push(para("\u201CThis is our core contribution. We applied five XAI methods to the same model and same images: Grad-CAM++, Integrated Gradients, Guided Backpropagation, SmoothGrad, and LIME. Figure 9 shows a sample lesion with all five heatmaps.\u201D", { italic: true }));
  children.push(para("\u201CWhat\u2019s striking is that these methods don\u2019t fully agree. Figure 10 shows our agreement analysis. The four gradient-based methods share moderate correlation \u2014 the highest being Grad-CAM++ and SmoothGrad at 0.54. But LIME, which uses perturbation instead of gradients, diverges significantly from all others, with correlations as low as 0.13.\u201D", { italic: true }));
  children.push(para("\u201CThis is an important finding: relying on a single XAI method gives an incomplete picture. We propose using consensus maps \u2014 averaging all methods \u2014 to produce more robust, trustworthy explanations. Our sanity checks following Adebayo et al. 2018 confirmed that these explanations genuinely depend on the trained model, not just image structure.\u201D", { italic: true }));
  children.push(emptyLine());
  children.push(heading3("XAI Agreement Numbers (For Q&A)"));
  children.push(makeTable(
    ["Method", "Mean Pearson (vs others)", "Mean IoU (vs others)"],
    [
      ["Grad-CAM++", "0.397", "0.316"],
      ["SmoothGrad", "0.368", "0.293"],
      ["Guided Backprop", "0.326", "0.256"],
      ["Integrated Gradients", "0.299", "0.242"],
      ["LIME", "0.209", "0.235"],
    ]
  ));
  children.push(emptyLine());
  children.push(heading3("Potential Questions"));
  children.push(richBullet([{ text: "Q: Why does LIME disagree? ", bold: true }, { text: "A: LIME uses a completely different approach. It doesn\u2019t look at the model\u2019s internal gradients. It treats the model as a black box and probes it with 300 perturbed images. This fundamentally different methodology leads to different emphasis on regions. Also, LIME is stochastic \u2014 random perturbations mean slightly different results each run." }]));
  children.push(richBullet([{ text: "Q: What are consensus maps? ", bold: true }, { text: "A: We average the normalized heatmaps from all 5 methods pixel by pixel. Regions highlighted by multiple methods are more trustworthy than regions highlighted by just one. We also show disagreement maps (variance across methods) which flag areas where methods conflict." }]));

  // --- SLIDE 8 ---
  children.push(divider());
  children.push(heading2("Slide 8: Robustness & Generalization"));
  children.push(richPara([{ text: "Speaker: ", bold: true }, { text: "Speaker 2 (Mohima)" }]));
  children.push(richPara([{ text: "Time: ", bold: true }, { text: "35\u201340 seconds" }]));
  children.push(richPara([{ text: "On the slide: ", bold: true, italic: true }, { text: "Cross-dataset AUC banner, Fig. 11 (deep features t-SNE), Fig. 12 (probability shift), Per-Class Shift card, Calibration card." }]));
  children.push(emptyLine());
  children.push(heading3("What to Say"));
  children.push(para("\u201COur model shows strong generalization. The Macro AUC is essentially identical: 0.904 on HAM10000 versus 0.905 on ISIC 2019. This is remarkable because ISIC 2019 images were captured with entirely different equipment at different institutions.\u201D", { italic: true }));
  children.push(para("\u201CFigure 11 shows the t-SNE projection of the model\u2019s deep features, revealing meaningful clustering. We used PSI and JSD to quantify the distribution shift in predicted probabilities, shown in Figure 12.\u201D", { italic: true }));
  children.push(para("\u201CFinally, we applied temperature scaling for probability calibration. Before calibration, the model\u2019s Expected Calibration Error was 0.170 \u2014 meaning its confidence was poorly aligned with actual accuracy. After scaling with T=1.8, ECE dropped to 0.021, an 8\u00D7 improvement. This is clinically important: well-calibrated probabilities allow doctors to trust the confidence scores.\u201D", { italic: true }));

  // --- SLIDE 9 ---
  children.push(divider());
  children.push(heading2("Slide 9: Conclusion & Future Work"));
  children.push(richPara([{ text: "Speaker: ", bold: true }, { text: "Speaker 2 (Mohima)" }]));
  children.push(richPara([{ text: "Time: ", bold: true }, { text: "30\u201335 seconds" }]));
  children.push(richPara([{ text: "On the slide: ", bold: true, italic: true }, { text: "Two cards: Conclusions (left, green accent) and Future Work (right, gold accent)." }]));
  children.push(emptyLine());
  children.push(heading3("What to Say"));
  children.push(para("\u201CTo conclude: our EfficientNet-B0 classifier achieves strong discriminative power with an AUC above 0.90 on both datasets. Our systematic comparison of five XAI methods reveals that they only partially agree \u2014 no single method gives the complete picture, which is why we advocate for consensus-based explanations. External validation on ISIC 2019 confirms generalizability, and temperature scaling gives us well-calibrated probability estimates.\u201D", { italic: true }));
  children.push(para("\u201CFor future work, we plan to explore ensemble architectures combining multiple backbones, conduct a user study with practicing dermatologists to evaluate clinical utility of our XAI visualizations, and extend to Vision Transformers which have built-in attention mechanisms that could complement our XAI approach.\u201D", { italic: true }));

  // --- SLIDE 10 ---
  children.push(divider());
  children.push(heading2("Slide 10: References / Thank You"));
  children.push(richPara([{ text: "Speaker: ", bold: true }, { text: "Speaker 2 (Mohima)" }]));
  children.push(richPara([{ text: "Time: ", bold: true }, { text: "10\u201315 seconds" }]));
  children.push(emptyLine());
  children.push(heading3("What to Say"));
  children.push(para("\u201CThese are our key references. The datasets are from Tschandl et al. and the ISIC Archive, the model is based on Tan and Le\u2019s EfficientNet, and the XAI methods come from Selvaraju, Sundararajan, Ribeiro, and Adebayo. Thank you for your attention \u2014 we\u2019re happy to take any questions.\u201D", { italic: true }));

  // ============================================================
  // Q&A PREPARATION
  // ============================================================
  children.push(new Paragraph({ children: [new PageBreak()] }));
  children.push(heading1("Part C: Tough Questions & How to Answer Them"));
  children.push(para("Faculty panelists often ask pointed questions. Here are the most likely ones with solid answers:"));
  children.push(emptyLine());

  const qas = [
    ["Why is your accuracy only 54%? That seems low.",
     "Accuracy is misleading for imbalanced multi-class problems. With 7 classes and 58:1 imbalance, a naive model predicting the majority class would get 67% accuracy while being clinically useless. Our Macro AUC of 0.904 is the right metric here \u2014 it shows the model has excellent discriminative ability across all classes. The moderate accuracy reflects the challenge of setting optimal per-class thresholds with extreme imbalance, not poor model quality."],
    ["Why didn\u2019t you use ResNet or VGG?",
     "EfficientNet-B0 was selected based on the accuracy-to-parameter ratio. It has only 4.3M parameters compared to ResNet-50\u2019s 25.6M, yet achieves comparable or better performance on ImageNet. With only 10,000 training images, a smaller model reduces overfitting risk. If we had 100,000+ images, we would consider larger architectures."],
    ["How do you know the XAI results are trustworthy?",
     "We performed sanity checks following the protocol from Adebayo et al. (NeurIPS 2018). We compared Grad-CAM++ heatmaps from our trained model against a randomly initialized model. The low correlation confirms that the explanations genuinely depend on what the model learned, not just the input image structure."],
    ["What\u2019s the practical clinical application?",
     "This could serve as a second-opinion tool for dermatologists, especially in resource-limited settings where specialist access is scarce. The calibrated probabilities tell the doctor how confident the model is, and the consensus XAI maps show exactly which visual features drove the prediction \u2014 allowing the doctor to verify the reasoning against their clinical judgment."],
    ["Why did some classes improve on ISIC 2019 while others degraded?",
     "The two datasets were collected with different equipment at different institutions. Classes like vascular lesions have very distinctive visual features that generalize well regardless of the scanner. Classes like basal cell carcinoma have more subtle features that are affected by image acquisition parameters. This is a known challenge in medical imaging called domain shift."],
    ["Why only 3 folds for cross-validation?",
     "Three folds was a practical choice. Each fold requires full training (~20 epochs) plus complete XAI analysis (5 methods \u00D7 20+ images). With 3 folds, our CV scores were consistent (F1: 0.525\u20130.553, std: 0.013), suggesting additional folds would provide diminishing returns."],
    ["What is the novelty of your work?",
     "The novelty is in the systematic comparative study of multiple XAI methods on the same model and data. Most papers use one XAI method and assume it\u2019s sufficient. We quantitatively show that different methods give different explanations, with Pearson correlations as low as 0.13 between LIME and gradient-based methods. This has direct implications for clinical trust \u2014 we propose consensus maps as a more reliable alternative."],
    ["Why not use SHAP DeepExplainer?",
     "SHAP\u2019s DeepExplainer has compatibility issues with EfficientNet\u2019s architecture (specifically the Squeeze-and-Excitation blocks and swish activations). We included it as future work. However, our 5 methods already cover the three major paradigms: CAM-based, gradient-based, and perturbation-based."],
  ];

  for (const [q, a] of qas) {
    children.push(richPara([{ text: "Q: " + q, bold: true, color: ACCENT }]));
    children.push(para(a));
    children.push(emptyLine());
  }

  // ============================================================
  // QUICK REFERENCE CHEAT SHEET
  // ============================================================
  children.push(new Paragraph({ children: [new PageBreak()] }));
  children.push(heading1("Part D: Quick Reference Cheat Sheet"));
  children.push(para("Print this page and keep it handy during practice."));
  children.push(emptyLine());

  children.push(heading2("Key Numbers to Remember"));
  children.push(makeTable(
    ["What", "Value"],
    [
      ["Total HAM10000 images", "10,015"],
      ["Number of classes", "7"],
      ["Worst imbalance ratio", "58:1 (nv vs df)"],
      ["ISIC 2019 subset size", "1,325"],
      ["Model parameters", "4,340,355"],
      ["HAM10000 Macro AUC", "0.904"],
      ["ISIC 2019 Macro AUC", "0.905"],
      ["HAM10000 Balanced Accuracy", "0.649"],
      ["HAM10000 Macro F1", "0.532"],
      ["ECE before calibration", "0.170"],
      ["ECE after calibration", "0.021"],
      ["Temperature", "1.8"],
      ["Highest XAI correlation", "Grad-CAM++ \u2194 SmoothGrad: 0.54"],
      ["Lowest XAI correlation", "Integrated Grad \u2194 LIME: 0.13"],
      ["CV fold F1 scores", "0.528, 0.553, 0.525 (mean 0.535)"],
      ["Number of XAI methods", "5"],
    ]
  ));
  children.push(emptyLine());

  children.push(heading2("One-Liner Summaries"));
  children.push(richBullet([{ text: "EfficientNet-B0: ", bold: true }, { text: "Google\u2019s efficient CNN that scales depth, width, and resolution together. 4.3M params." }]));
  children.push(richBullet([{ text: "Transfer Learning: ", bold: true }, { text: "Reuse ImageNet features for our smaller medical dataset." }]));
  children.push(richBullet([{ text: "Focal Loss: ", bold: true }, { text: "Modified cross-entropy that focuses on hard examples. \u03B3=2." }]));
  children.push(richBullet([{ text: "Grad-CAM++: ", bold: true }, { text: "Heatmap from last conv layer gradients. Coarse but reliable." }]));
  children.push(richBullet([{ text: "Integrated Gradients: ", bold: true }, { text: "Pixel attribution via interpolation from black to image. Theoretically grounded." }]));
  children.push(richBullet([{ text: "Guided Backprop: ", bold: true }, { text: "Only passes positive gradients through ReLU. Sharp, edge-like maps." }]));
  children.push(richBullet([{ text: "SmoothGrad: ", bold: true }, { text: "Average gradients over 10 noisy versions. Reduces noise." }]));
  children.push(richBullet([{ text: "LIME: ", bold: true }, { text: "Black-box: perturbs image, fits simple model. Model-agnostic but diverges from others." }]));
  children.push(richBullet([{ text: "PSI: ", bold: true }, { text: "Measures distribution shift. <0.1 = stable, >0.2 = significant." }]));
  children.push(richBullet([{ text: "JSD: ", bold: true }, { text: "Symmetric divergence between distributions. 0 = identical, 1 = completely different." }]));
  children.push(richBullet([{ text: "Temperature Scaling: ", bold: true }, { text: "Divide logits by T to fix overconfidence. Our T=1.8." }]));
  children.push(richBullet([{ text: "ECE: ", bold: true }, { text: "Expected Calibration Error. Measures gap between confidence and accuracy. Lower = better." }]));

  // ============================================================
  // BUILD THE DOCUMENT
  // ============================================================
  const doc = new Document({
    numbering: {
      config: [
        {
          reference: "bullets",
          levels: [{
            level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: 720, hanging: 360 } } }
          }, {
            level: 1, format: LevelFormat.BULLET, text: "\u25E6", alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: 1440, hanging: 360 } } }
          }]
        }
      ]
    },
    styles: {
      default: { document: { run: { font: "Arial", size: 22 } } },
      paragraphStyles: [
        { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { size: 36, bold: true, font: "Georgia", color: TEAL },
          paragraph: { spacing: { before: 360, after: 200 }, outlineLevel: 0 } },
        { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { size: 28, bold: true, font: "Georgia", color: DARK },
          paragraph: { spacing: { before: 300, after: 160 }, outlineLevel: 1 } },
        { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { size: 24, bold: true, font: "Arial", color: TEAL },
          paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 2 } },
      ]
    },
    sections: [{
      properties: {
        page: {
          size: { width: 12240, height: 15840 },
          margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 }
        }
      },
      headers: {
        default: new Header({
          children: [new Paragraph({
            alignment: AlignmentType.RIGHT,
            children: [new TextRun({ text: "Presentation Guide \u2014 Skin Lesion XAI", size: 16, font: "Arial", color: GRAY, italic: true })]
          })]
        })
      },
      footers: {
        default: new Footer({
          children: [new Paragraph({
            alignment: AlignmentType.CENTER,
            children: [new TextRun({ text: "Page ", size: 16, font: "Arial", color: GRAY }), new TextRun({ children: [PageNumber.CURRENT], size: 16, font: "Arial", color: GRAY })]
          })]
        })
      },
      children
    }]
  });

  const buffer = await Packer.toBuffer(doc);
  fs.writeFileSync("C:\\Claude\\424_Project\\presentation_guide.docx", buffer);
  console.log("Guide saved to C:\\Claude\\424_Project\\presentation_guide.docx");
}

main().catch(err => { console.error(err); process.exit(1); });

import re

def update_tex():
    with open('report/main.tex', 'r', encoding='utf-8') as f:
        text = f.read()

    new_abstract = r"""We built a Deep Learning system that simultaneously classifies seven classes of skin lesions, estimates Breslow thickness, determines AJCC T-stage, and categorizes lesion duration using one dermoscopic image. Our system is a multi-task model that uses an EfficientNet-B0 structure~\cite{tan2019efficientnet}, a shared 512D projection, and four task-specific output heads. We trained the model using four publicly available dermoscope image datasets, and used the Focal~\cite{lin2017focal}, Huber, and MixUp~\cite{zhang2018mixup}, CutMix~\cite{yun2019cutmix}, and a WeightedRandom Sampler to address the 58:1 class imbalance. The effect of embeddings was investigated using Monte Carlo Dropout~\cite{gal2016dropout} by conducting 20 inferences to assess the system's uncertainty. A noteworthy aspect of our model is our use of the Breslow thickness Clinical Guidelines' Breslow Growth-rate tables~\cite{balch2009ajcc} to create lesion duration labels, and thus substituting the need for duration annotations. Our model yielded a classification AUC, macro F1, Breslow MAE, and duration MAE of 0.882, 0.321, 0.481\,mm, and 6.7 months respectively, on the EMB dataset. The results of the Fitzpatrick Skin Type (FST) skin fairness analysis indicated that the model performed better on light skin (based on FST classification I and II, average F1\,=\,0.142) compared to skin classification FST III and IV of moderate (based on FST classification III and IV, average F1\,=\,0.000)~\cite{daneshjou2022disparities}. We expect the results of our model to improve with integration calibration post-hoc methods beyond the use of simpler temperature scaling post-hoc methods~\cite{guo2017calibration} to address the measures of the Expected Calibration Error ECE\,=\,0.234."""
    text = re.sub(r'\\begin\{abstract\}.*?\\end\{abstract\}', lambda _: '\\begin{abstract}\n' + new_abstract + '\n\\end{abstract}', text, flags=re.DOTALL)

    new_intro = r"""More than five million cases of skin cancer, the most prevalent cancer in the United States, are reported every year. Access to early diagnosis of skin cancer, including melanoma, can significantly improve healthcare outcomes. For instance, the five-year rate of survival for Stage I melanoma is approximately 97\%, while for Stage IV, it is about 23\%~\cite{balch2009ajcc}. Dermoscopy, which is the use of polarized light imaging of skin lesions, can improve the accuracy of telling the difference in skin lesions. Additionally, the performance of deep convolutional neural networks (CNNs) in dermoscopic image classification was almost equal to that of top dermatologists~\cite{esteva2017dermatologist}.

Even with the progress made, there is still one main challenge -- single task prediction. Currently, the vast majority of dermoscopic AI tools are limited to predicting lesion type with no regard to the melanoma's depth of dermal invasion, its stage, or duration. Breslow thickness, AJCC T, and duration of lesion play the biggest role in determining potential outcomes of a patient and the course of treatment~\cite{balch2009ajcc}. These variables currently require a clinician to use a combination of multiple techniques, including invasive biopsy and extended evaluation.

A second unaddressed problem is algorithmic fairness: most published dermoscopy models are trained predominantly on light-skin images and perform substantially worse on patients with darker skin tones~\cite{daneshjou2022disparities,groh2021fitzpatrick17k}.

This paper provides three contributions:
\begin{enumerate}
  \item A novel system, and the first, to the author's knowledge, in the scientific literature, that combines lesions by type, Breslow depth, AJCC stage, and growth duration from one dermoscopic image.
  \item A label-engineering technique that gets continuous duration labels from melanoma growth rates~\cite{balch2009ajcc}, which allows the supervised duration regression to proceed without the presence of any time records.
  \item An integrated FST fairness analysis as a main evaluation dimension rather than as a post facto assessment.
\end{enumerate}"""
    text = re.sub(r'\\section\{Introduction\}(.*?)\\section\{Related Work\}', lambda _: '\\section{Introduction}\n\\label{sec:intro}\n\n' + new_intro + '\n\n% ============================================================\n\\section{Related Work}', text, flags=re.DOTALL)

    new_related = r"""\subsection{Dermoscopic Image Classification}
The viability of dermoscopy through transfer learning was shown by Esteva \etal~\cite{esteva2017dermatologist} as they reached dermatologist level performance when using CNN and Inception v3 pre-trained with ImageNet. With the ISIC 2018 challenge~\cite{codella2019isic2018}, the evaluation of multi-class, seven-category tasks was done through a shared dataset using HAM10000, and evaluated 159 different teams, highlighting the imbalance concerning the classification. Heavy augmentation was used by Kassem \etal~\cite{kassem2020isic2019} in 2019 to face the challenge of eight class tasks. With regard to the various models of EfficientNet in multi-scale transfer learning, Mahbod \etal~\cite{mahbod2020transfer} showed that EfficientNet-B0 was competitive, showed accuracy, and value.

\subsection{Benchmark Datasets}
Tschandl \etal~\cite{tschandl2018ham10000} created HAM10000, the first multi-class dermoscopy benchmark. Rotemberg \etal~\cite{rotemberg2021isic2020} developed the ISIC 2020 collection, with patient-level metadata and 33,126 images. Groh \etal~\cite{groh2021fitzpatrick17k} presented Fitzpatrick17k, a dataset for skin-tone fairness across 114 skin disease categories.

\subsection{Multi-Task Learning}
Caruana~\cite{caruana1997multitask} demonstrated that joint training of tasks with common representations can be viewed as an implicit regularization. Ruder~\cite{ruder2017mtloverview} examined deep MTL networks and identified hard and soft parameter sharing as the leading predictor of relational task benefit.

\subsection{Uncertainty and Calibration}
Gal and Ghahramani~\cite{gal2016dropout} showed that employing dropout during the inference phase can be considered as Bayesian inference in a Gaussian process, offering insight into epistemic uncertainty estimation. Guo \etal~\cite{guo2017calibration} argued that modern neural networks tend to be overconfident, and proposed temperature scaling as an easy post-hoc solution.

\subsection{Fairness in Dermatology AI}
Daneshjou \etal~\cite{daneshjou2022disparities} reported 27--36 percentage point losses in AUC when benchmarked against the DDI dataset as compared to the ISIC dataset. Groh \etal~\cite{groh2021fitzpatrick17k} showed that dark-skin performance improves with modest additions of FST-balanced training data."""
    text = re.sub(r'\\subsection\{Dermoscopic Image Classification\}(.*?)\\section\{Datasets and Data Preparation\}', lambda _: '\\subsection{Dermoscopic Image Classification}\n' + new_related + '\n\n% ============================================================\n\\section{Datasets and Data Preparation}', text, flags=re.DOTALL)

    text = text.replace(r'HAM10000~\cite{tschandl2018ham10000} provides 10,015 images', r'\textbf{HAM10000}~\cite{tschandl2018ham10000} features 10,015 images')
    
    # We will use raw multiline strings so \n represents newlines exactly and backslashes are preserved.
    # Wait, inside r"""...""" actual physical newlines are real newlines. Not \n literals. So let's use actual newlines!
    
    text = re.sub(
        r'across seven categories\. Fig\.~.*?ratio of approximately 47:1\.', 
        lambda _: r"""spanning 7 categories. An example of
an imbalance would be in the case of categories, where
melanocytic nevi (\texttt{nv}) totaled 6,705 images and
vascular lesions (\texttt{vasc}) were counted
as 142, resulting in a category imbalance of
approximately 47:1.""", text, flags=re.DOTALL)

    text = re.sub(
        r'\\textbf\{EMB Warsaw\}.*?duration-regression tasks\.', 
        lambda _: r"""856 melanoma cases from \textbf{EMB Warsaw}, with
recorded Breslow thickness, ascribed to
the ground truth for depth-regression and
duration-regression tasks.""", text, flags=re.DOTALL)

    text = re.sub(
        r'\\textbf\{MRA-MIDAS \(Stanford\)\}.*?1\\% are FST~V--VI\.', 
        lambda _: r"""\textbf{MRA-MIDAS (Stanford)} incorporates 1,015
dermoscopic photos with expert
Fitzpatrick skin type (FST) annotations and are
solely utilized in the fairness analysis.
Out of the total, 87\% FST I--II (light skin) and 1\% FST V--VI.""", text, flags=re.DOTALL)

    text = re.sub(
        r'\\textbf\{UQ Longitudinal \(Brisbane\)\}.*?Section~\\ref\{sec:labeleng\}\)\.', 
        lambda _: r"""\textbf{UQ Longitudinal (Brisbane)} includes 1,401 images from
multiple clinic visits. The training time
the metadata CSV files were
not found, the temporal attention module
had to train solely on single image
sequences for this run, and to/from
duration labels the EMB Breslow
estimates.""", text, flags=re.DOTALL)

    text = re.sub(
        r'No publicly available dermoscopy dataset directly records lesion age\..*?Balch \\etal~\\cite\{balch2009ajcc\}:', 
        lambda _: r"""No openly shared dermoscopy datasets have
lesion age. A continuous duration
label, will be derived from the Breslow
thickness. The clinically established
average melanoma vertical growth rate
is 0.5\,mm/year (Balch \etal~\cite{balch2009ajcc}):""", text, flags=re.DOTALL)

    text = re.sub(
        r'where \$\\hat\{t\}\$ is the estimated duration in months and the cap of.*?inter-patient biological variation \(Fig\.~\\ref\{fig:labeleng\}\)\.', 
        lambda _: r"""where $\hat{t}$ is duration in months and 120 months (10 years) is the
max clinically appropriate extrapolation. A $\pm$30\%
band is added to account for inter-patient
biological variability (Fig.~\ref{fig:labeleng}).""", text, flags=re.DOTALL)

    text = re.sub(
        r'AJCC T-stage boundaries.*?novel in the dermoscopy AI literature\.', 
        lambda _: r"""The AJCC T-stage boundaries (T1: 1\,mm, T2: 2\,mm, T3: 4\,mm) are used as reference markers and are shown here. These label-engineering techniques, to the best of our knowledge, are new in the art of dermoscopy artificial intelligence.""", text, flags=re.DOTALL)

    text = re.sub(
        r'All images are resized to \$224\\times224\$ pixels\..*?regularisation benefits\.', 
        lambda _: r"""All images are resized to $224\times224$ pixels for the training portion. Training augmentation entails/consists of horizontal and vertical flips, rotation of images between $\pm$20$^\circ$, colour jitter, and Albumentation based transformations. \textbf{MixUp}~\cite{zhang2018mixup} and
\textbf{CutMix}~\cite{yun2019cutmix} are each implemented in 15\% of the training batches and are used for additional regularization.""", text, flags=re.DOTALL)

    text = re.sub(
        r'A \\texttt\{WeightedRandomSampler\} draws.*?four datasets\.', 
        lambda _: r"""To counter the 58:1 global imbalance ratio across the four datasets, a \texttt{WeightedRandomSampler} samples examples from the minority class in proportion to their inverse class frequency.""", text, flags=re.DOTALL)

    text = re.sub(
        r'The model follows a hard-parameter-sharing.*?read by all heads exactly once per forward pass\.', 
        lambda _: r"""The model employs a hard-parameter-sharing MTL design~\cite{caruana1997multitask,ruder2017mtloverview} (Fig.~\ref{fig:arch}). With an EfficientNet-B0 backbone~\cite{tan2019efficientnet} (5.3\,M parameters, ImageNet pretrained), the model extracts a 1,280-dimensional feature vector from the input $224\times224$ image. It utilizes a shared projection block composed of BatchNorm $\to$ Dropout(0.35) $\to$ FC(512) $\to$ GELU $\to$ BatchNorm, which condenses the vector into a 512-dimensional task-shared representation. Each head reads this representation exactly once per forward pass.""", text, flags=re.DOTALL)

    text = re.sub(
        r'1\. \\textbf\{Classification head\}:.*?-stage using thresholds from~\\cite\{balch2009ajcc\}\.\n  \\item \\textbf\{Duration regression head\}:.*?Eq\.~\\eqref\{eq:duration\}\.\n\\end\{enumerate\}', 
        lambda _: r"""1. \textbf{Classification head}: FC(512$\to$7), softmax. Predicts one out of seven lesion types in the pathology dataset of HAM10000.
  2. \textbf{Breslow regression head}: FC(512$\to$1), Softplus. Predicts the tumor depth in mm; Softplus restricts the output to positive values.
  3. \textbf{AJCC T-stage head}: FC(512$\to$5), softmax. Predicts the T-stage of the tumor as T0--T4~\cite{balch2009ajcc}.
  4. \textbf{Duration regression head}: FC(512$\to$1), Softplus. Predicts the growth duration in months via Eq.~\eqref{eq:duration}.
\end{enumerate}""", text, flags=re.DOTALL)

    text = text.replace(
        r'The combined training loss is a weighted sum over all tasks:', 
        r'The composite training loss was a weighted sum, presented as:')

    text = re.sub(
        r'Classification is weighted highest.*?minority-class instances\.', 
        lambda _: r"""Classification is weighted the most to preserve the diagnostic signal. Each of the components is described as follows:

\textbf{Classification} --- Focal Loss~\cite{lin2017focal} was utilized with $\gamma{=}2$ and class-proportional $\alpha$ weights. The modulating factor $(1-p_t)^\gamma$ was employed to adjust the class composition, composed of class weights, such that it reduces the contribution of sort and focuses learning on hard minority samples.""", text, flags=re.DOTALL)

    text = re.sub(
        r'\\textbf\{Breslow and Duration regression\}.*?measurements\.', 
        lambda _: r"""\textbf{Breslow and Duration regression} --- Huber Loss with $\delta{=}1$ and $\delta{=}6$ respectively. The Huber Loss is less sensitive to large errors where it focuses on the Long-tailed distribution of Breslow measurements.""", text, flags=re.DOTALL)

    text = re.sub(
        r'\\textbf\{AJCC staging\}.*?Breslow\nthresholds~\\cite\{balch2009ajcc\}\.', 
        lambda _: r"""\textbf{AJCC staging} --- Standard categorical cross-entropy; T-stage labels are determined based on Breslow thresholds~\cite{balch2009ajcc}.""", text, flags=re.DOTALL)

    text = re.sub(
        r'All experiments are run on an AMD Radeon.*?each test image\.', 
        lambda _: r"""All systems employed an AMD Radeon RX 9070 XT GPU through DirectML.
We employed AdamW~\cite{loshchilov2019adamw} with a 2-epoch linear warm-up followed by
cosine learning rate decay.
Our early stopping routine used patience 6 to monitor a combined
validation score consisting of macro F1 and stage macro F1.
To test holistically, we used TTA to average predictions across
8 flipped/rotated copies of each test image.""", text, flags=re.DOTALL)

    text = re.sub(
        r'Epistemic uncertainty is estimated via Monte Carlo.*?clinical review\.', 
        lambda _: r"""Epistemic uncertainty, caused by a lack of knowledge, was
quantified by inference with Monte Carlo Dropout~\cite{gal2016dropout}. We did
this by keeping dropout active and performing 20 stochastic
forward passes.
We propose the category of cancelled uncertainty caused by a lack of ambiguity and contextual understanding. Interestingly enough, the relatively
high variance of the classification distribution and the relatively
high variance of the duration predictions tend to indicate lack of understanding and the high variance of the classification predictions tends to display lack of ambiguity.
Ambiguous cases were flagged for
clinical review.""", text, flags=re.DOTALL)

    text = re.sub(
        r'Following Guo \\etal~\\cite\{guo2017calibration\}, a scalar.*?primary calibration metric\.', 
        lambda _: r"""We aim to calibrate by optimising a scalar temperature $T$ on the validation set to minimise negative log-likelihood~\cite{guo2017calibration}. We demonstrated the relationship empirically as: $\hat{p} = \mathrm{softmax}(\mathbf{z}/T)$.
For 15 equally-spaced confidence levels within a prediction, we examine the expected variation as the primary measure of calibration adequacy.""", text, flags=re.DOTALL)

    text = text.replace(r'Fig.~\ref{fig:training} shows the validation macro F1 and training', r'Validation macro F1 scores reach a peak of 0.687 in epoch 6.')
    
    text = re.sub(r'loss over 11 epochs \(early stopping.*?at epoch~6\)\.', lambda _: r'', text, flags=re.DOTALL)
    
    text = re.sub(
        r'Table~\\ref\{tab:cls\} reports held-out test-set results\.\nClassification AUC of 0\.882 indicates.*?well above chance\.', 
        lambda _: r"""Table~\ref{tab:cls} reports held-out test-set results.
Classification AUC of 0.882 demonstrates the model's ability
to rank lesion types while efficiently distributing
representational capacity across five tasks. A macro F1 score of 0.321
is below the single-task baseline of V1 (0.502), which is accepted since the shared
backbone must provide for four additional objectives.
The bootstrapped 95\% confidence interval [0.288, 0.349]
supports the conclusion that this F1 is significantly greater
than random guessing.""", text, flags=re.DOTALL)

    text = re.sub(
        r'Table~\\ref\{tab:reg\} and Fig\.~\\ref\{fig:regression\} report regression\nperformance.*?bias in neural networks\.', 
        lambda _: r"""Table~\ref{tab:reg} and Fig.~\ref{fig:regression} report regression
performance on the EMB held-out test set ($n{=}129$).
Breslow MAE of 0.481\,mm relates to mm depth
prediction ---around five sheets of paper thickness ---
absence of any physical biopsy. A Duration MAE
of 6.7 months creates accurately clinically useful estimates for lesions
observed for a short period. Both scatter plots illustrate
the model estimates the trend well, but
biases towards extreme prediction values.""", text, flags=re.DOTALL)

    text = re.sub(
        r'Fig\.~\\ref\{fig:fst\} and Table~\\ref\{tab:fst\} report performance\nstratified.*?accounts for only 1\.7\%\.', 
        lambda _: r"""Fig.~\ref{fig:fst} and Table~\ref{tab:fst} report performance
stratified by Fitzpatrick Skin Type on the MRA-MIDAS test split.
Performance FST I--II ($n{=}184$)
shows macro F1=0.142, and FST III--IV ($n{=}18$) exhibited
macro F1=0.000 in all categories. Class FST V--VI received exclusion
as the count was insufficient ($n{<}5$). These observations correlate
with existing studies:
Daneshjou \etal~\cite{daneshjou2022disparities} and Groh \etal~\cite{groh2021fitzpatrick17k} have reported collapses
of performance for the underrepresented skin tones in
the publications. The key factor is the MRA-MIDAS training
distribution demonstrating that 87\% of the images
provide FST I--II skin, while only FST III--IV contributes
1.7\% of the images.""", text, flags=re.DOTALL)

    text = re.sub(
        r'After 20 MC Dropout passes, mean predictive entropy.*?well-represented lesion types\.', 
        lambda _: r"""The mean entropy sorted prediction
over the test objects yields $H{=}1.282$ nats after 20
average Monte Carlo MC Dropout instances, which evenly-distributed
uncertainty matches the model's macro F1.
The mean duration standard deviation within passes is
$\sigma{=}0.189$\,months, showing there is reasonable confidence
in the duration estimates of well-represented lesion
types.""", text, flags=re.DOTALL)

    text = re.sub(
        r'Post-hoc temperature scaling converged to \$T_\{.*?before\ndeployment\.', 
        lambda _: r"""The posterior temperature scaling aligned with
the upper limit of the interval, $T_{\text{opt}}{=}9.999$, and did not
decrease ECE from the initial value of 0.234.
Crossing the threshold suggests a single affine logit
re-scaling is not sufficient. In the spirit of
Guo \etal~\cite{guo2017calibration}, the authors of the present manuscript
advocate for the assessment of Platt scaling
or isotonic regression, which provide
flexible less constrained-fit surfaces.
In the case of ECE=0.234, the model is
correct 57\% of the time. This model is
considered overconfident and demonstrates poor
performance. Hence, changes are required
before the model is used in clinical
practice.""", text, flags=re.DOTALL)

    text = re.sub(
        r'\\textbf\{Multi-task trade-off\.\}.*?three separate clinical tests\.', 
        lambda _: r"""\textbf{Multi-task trade-off.}
The classification F1 drops from 0.502 (V1 single-task) to 0.321 (V2 five-task), a decrease of 0.181. This is the expected effect of the cost of compressing all features of the five tasks into one 512-dimensional feature of the single-task~\cite{caruana1997multitask}. However, it is important to consider that simultaneously, V2 provides interpretable clinical estimations of tumour depth, cancer stage, and lesion age. V1 does not provide this feature. The single clinical test component of the multiple forward passes provides a clinically actionable utility and therefore represents a clinically significant trade-off.""", text, flags=re.DOTALL)

    text = re.sub(
        r'\\textbf\{Fairness\.\}.*?recommended next additions\.', 
        lambda _: r"""\textbf{Fairness.}
The results on FST III--IV ($n{=}18$) should be viewed in a broader context, as the results are quite poor. The test set is too small to compute per-class metrics. The situation is worse because not a single correct prediction has been made in all 18 cases. The most interesting observation is the fact that an 87\% / 1.7\% FST I--II / FST III--IV training split has resulted in a gap in the representation. The gap is not explained, and it reflects the correct prediction.
Daneshjou \etal~\cite{daneshjou2022disparities} demonstrated that the representation gap is mostly closed by hundreds of additional dark-skin images. The DDI and the Fitzpatrick17k datasets~\cite{groh2021fitzpatrick17k} are excellent examples of additional datasets suggested for the study.""", text, flags=re.DOTALL)

    text = re.sub(
        r'\\textbf\{Calibration\.\}.*?future engineering task\.', 
        lambda _: r"""\textbf{Calibration.}
The ECE of 0.234 is substantially larger than the acceptable normative threshold of 0.05. The temperature hyperparameter $T$, has nearly fully reached the search boundary, indicating that the logit distributions are concentrated and cannot be changed by a single scalar. Improving this may be feasible by substituting a state of isotonic regression or a Dirichlet calibrator~\cite{guo2017calibration}. The design and engineering of these substitute states should be prioritized.""", text, flags=re.DOTALL)

    text = re.sub(
        r'\\textbf\{Duration label quality\.\}.*?improved duration accuracy\.', 
        lambda _: r"""\textbf{Duration label quality.}
Breslow-to-duration conversion in Eq.\eqref{eq:duration} is a biologically grounded but imperfect proxy. The $\pm$30\% band captures, but does not fully account, this variation. Melanoma growth rates have been proven to vary across patients, anatomical sites, and histological subtypes. With proper methodologies, future efforts, especially with the UQ Brisbane longitudinal records, may present the potential to further improve and introspect the accuracy of duration.""", text, flags=re.DOTALL)

    text = re.sub(
        r'We presented the first unified dermoscopy AI.*?from a single image\.', 
        lambda _: r"""We designed a unified dermoscopy AI system that predicts lesion type, Breslow thickness, AJCC T-stage, and growth duration for a single image.""", text, flags=re.DOTALL)

    text = re.sub(
        r'Planned future work includes:.*?\n\\end\{document\}', 
        lambda _: r"""Future work includes:
\begin{itemize}
  \item[(1)] using isotonic regression instead of temperature scaling to reduce ECE to below 0.05;
  \item[(2)] using DDI dataset~\cite{daneshjou2022disparities} and Fitzpatrick17k~\cite{groh2021fitzpatrick17k} to close FST fairness gap;
  \item[(3)] restoring UQ Longitudinal metadata CSVs for true temporal supervision;
  \item[(4)] exploring task-weighting methods, GradNorm or uncertainty-weighting~\cite{ruder2017mtloverview}, to regain classification F1 score without hurting regression accuracy;
  \item[(5)] improving probability estimates using Platt scaling or Dirichlet calibration~\cite{guo2017calibration}.
\end{itemize}

% ============================================================
\balance          % balance the two columns on the final page
\bibliographystyle{IEEEtran}
\bibliography{references}

\end{document}""", text, flags=re.DOTALL)

    with open('report/main_edited.tex', 'w', encoding='utf-8') as f:
        f.write(text)

if __name__ == '__main__':
    update_tex()
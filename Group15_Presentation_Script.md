# Group 15 Presentation Slides & Video Pitch Script

**Course:** ID5030 - Machine Learning in Science and Applications (January - May, 2026)  
**Project Title:** Predicting Mohs Hardness and Crystal System of Minerals Using Machine Learning  
**Group Number:** 15  
**Team Members:**  
*   NVS Chandu (Roll No: MM22B044)  
*   Devanarayanan V S (Roll No: MM22B025)  
*   Arun Barwa (Roll No: MM22B019)  

---

## 1. Overview of Speaking Allocations & Time Budget
To achieve an exact 10-minute presentation with a uniform contribution, the speaking parts are distributed as follows:

*   **Chandu:** Slides 2, 5, 8, 12 (Crystal Classifier), 13 (part) $\approx$ **3 mins 30 secs**
*   **Devanarayanan:** Slides 3, 6, 7, 10, 11, 13 (part) $\approx$ **4 mins 40 secs**
*   **Arun:** Slides 4, 9, 12 (Inverse Design & App Demo), 13 (part) $\approx$ **3 mins 40 secs**
*   **Intro & Outro (All):** Slides 1, 14, 15 $\approx$ **1 min**
*   **Total Duration:** $\approx$ **13 minutes** (including the live app demo).


---

## 2. Slide Outlines & Canva Guidelines

### Slide 1: Project Title Slide (All Members)
*   **Visuals:** Premium dark background, IIT Madras logo, Project title in high-contrast clean typography (e.g., Outfit or Montserrat).
*   **Slide Content:**
    *   Title: *Predicting Mohs Hardness and Crystal System of Minerals Using Machine Learning*
    *   Group Number: 15
    *   Team Members:
        *   NVS Chandu (MM22B044)
        *   Devanarayanan V S (MM22B025)
        *   Arun Barwa (MM22B019)
    *   Department of Metallurgical and Materials Engineering, IIT Madras
*   **Canva Slide Layout:** Minimalism, centered typography, subtle metallic accents.

### Slide 2: Introduction & Background (Speaker: Chandu)
*   **Visuals:** Graphic showing scratch hardness testing (Mohs scale), from Talc (1) to Diamond (10).
*   **Slide Content:**
    *   What is Mohs Hardness? (Friedrich Mohs, 1812; resistance to plastic deformation/scratching).
    *   Why predict it? (Traditional testing is time-consuming, requires specimen polishing, indentation testing, and microscopic measurement).
    *   Chemical Composition Descriptors (Total electrons, valence configuration, atomic weight, density, electronegativity, ionic/covalent radii).
*   **Canva Slide Layout:** Left-aligned text, right side features the Mohs scale visual gradient.

### Slide 3: Problem Statement & Research Gap (Speaker: Devanarayanan)
*   **Visuals:** A comparison graphic between Diamond and Graphite (both Carbon, but hardness 10 vs 1.5).
*   **Slide Content:**
    *   The Polymorphism Limit: Composition-only models cannot distinguish between polymorphs. Structure is the primary driver of mechanical behavior.
    *   Generative Data Limits: Synthetic datasets (like the Kaggle Playground S3E25 set) lack structural features and can miss underlying physical laws.
    *   **The Research Gap:** How severe is the domain shift when models trained on synthetic composition data are evaluated on real physical minerals? How can we bridge this gap?
*   **Canva Slide Layout:** High-contrast layout with split panels showing "Diamond (3D Covalent)" vs "Graphite (Layered van der Waals)".

### Slide 4: Motivation and Objectives (Speaker: Arun)
*   **Visuals:** A workflow flowchart leading from raw database scraping to inverse design.
*   **Slide Content:**
    *   **Project Objectives:**
        1. Clean synthetic data and establish baseline machine learning models.
        2. Develop a probabilistic regressor for calibrated uncertainty estimation.
        3. Compile and parse a clean real mineral database.
        4. Train structural-aware models by incorporating specific gravity and crystal system.
        5. Build a classifier to predict crystal system from composition alone.
        6. Implement a genetic algorithm for inverse material design.
*   **Canva Slide Layout:** Circular icon grid outlining the 6 core objectives.

### Slide 5: Methodology - Data Preprocessing & Feature Engineering (Speaker: Chandu)
*   **Visuals:** Formulas of the engineered features, flowchart showing outlier removal.
*   **Slide Content:**
    *   **Data Preprocessing:**
        *   Removed 76 rows with physically impossible values (e.g., density = 0).
        *   Applied Interquartile Range (IQR) outlier removal with a robust $3.0 \times \text{IQR}$ threshold, retaining 8,445 clean rows.
    *   **Feature Engineering:**
        *   Created 8 interaction features: Electron-to-density ratio ($f_{ed}$), Ionization-electronegativity product ($f_{ie}$), Covalent-to-vdw ratio ($f_{cv}$), etc.
*   **Canva Slide Layout:** Left-to-right process chevron: Clean Data $\rightarrow$ Outlier Filtering $\rightarrow$ Feature Generation.

### Slide 6: Methodology - Machine Learning Models (Deterministic Baselines) (Speaker: Devanarayanan)
*   **Visuals:** Three blocks showing the regression equations/concepts:
    1. *Ridge Regression:* Minimizes $L_{\text{Ridge}}(\beta) = \sum (y_i - x_i^T \beta)^2 + \alpha \sum \beta_j^2$.
    2. *Random Forest:* Bagging ensemble of $B=150$ decision trees, averaging predictions: $\hat{y} = \frac{1}{B} \sum T_b(x)$.
    3. *XGBoost:* Gradient Boosting framework, sequentially fitting trees to pseudo-residuals by minimizing regularized loss at each step $t$.
*   **Slide Content:**
    *   *Linear Baseline:* Ridge Regression with $\alpha = 1.0$ (checks for linear relationships).
    *   *Bagging Ensemble:* Random Forest Regressor using bootstrap samples and random feature subsets to reduce variance.
    *   *Boosting Ensemble:* XGBoost Regressor building trees sequentially, correcting prior errors with L1/L2 leaf-weight regularization.
*   **Canva Slide Layout:** 3-column layout (Ridge $\rightarrow$ Random Forest $\rightarrow$ XGBoost) with clean formulas and brief structural highlights.

### Slide 7: Methodology - Proposed Stochastic XGBoost Model (Speaker: Devanarayanan)
*   **Visuals:** Architecture diagram of the 3-stage model (Mean Model $\rightarrow$ Residual Correction $\rightarrow$ Log-Variance Uncertainty $\rightarrow$ Calibrated Outputs).
*   **Slide Content:**
    *   Stochastic Target Assumption: $Y|X = x \sim \mathcal{N}\left(\mu(x), \sigma^2(x)\right)$.
    *   **Three-Stage Framework:**
        1. *Mean Model:* Predicts initial expected hardness $\hat{\mu}_0(x) = f_{\text{XGB-mean}}(x)$.
        2. *Residual Correction:* Predicts residual $e_i = y_i - \hat{\mu}_0(x_i)$ via $\hat{r}(x) = f_{\text{XGB-res}}(x)$. Output is clipped to physical range $[0, 10]$: $\hat{\mu}(x) = \text{clip}(\hat{\mu}_0 + \hat{r}, 0, 10)$.
        3. *Log-Variance Model:* Trained on $\log((y_i - \hat{\mu}_i)^2 + \epsilon)$ to output raw uncertainty $\hat{\sigma}_{\text{raw}}(x)$.
    *   *Out-of-Fold Calibration:* Validates scale factor $s$ to align prediction intervals.
*   **Canva Slide Layout:** Clean flowchart with mathematical formulas mapped to each model stage.

### Slide 8: Methodology - Real Minerals & Crystal Classifier (Speaker: Chandu)
*   **Visuals:** Python parser code block (regex matching), crystal system symmetry table.
*   **Slide Content:**
    *   **Real Mineral Database:**
        *   Parsed public chemical databases to gather 3,112 mineral records.
        *   Extracted a clean subset of 637 minerals with experimentally measured Mohs hardness, specific gravity, and crystal system.
    *   **Chemical Formula Parser:**
        *   Wrote a recursive regex-based Python parser to extract elemental fractions from nested formulas like $\text{Ca}_5(\text{PO}_4)_3(\text{OH})$.
    *   **Crystal System Classifier:**
        *   Mapped 7 crystal systems to an ordinal scale representing increasing symmetry (Triclinic $\rightarrow$ Cubic).
*   **Canva Slide Layout:** Code block container alongside a clean table representing the symmetry hierarchy.

### Slide 9: Methodology - Genetic Algorithm & Streamlit Platform (Speaker: Arun)
*   **Visuals:** UI screenshot of the streamlit platform (`matdesign`), GA optimization loop diagram.
*   **Slide Content:**
    *   **Genetic Algorithm for Inverse Design:**
        *   Goal: Find a set of 11 composition descriptors that match a target hardness.
        *   Fitness: Minimize $|\hat{h}(x) - h_{\text{target}}|$ using the DEAP library.
        *   Parameters: Population of 100, 50 generations, blend crossover ($\alpha=0.5$).
    *   **Interactive Platform Deployment:**
        *   Streamlit app (`app.py`) integrating predictions, uncertainty bands, crystal classifier, SHAP explainability, sensitivity sweeps, and database browser.
*   **Canva Slide Layout:** Large mockup of the Streamlit dashboard on the right, GA parameters listed on the left.

### Slide 10: Results - Synthetic Performance & Stochastic Uncertainty (Speaker: Devanarayanan)
*   **Visuals:** Scatter plot of actual vs predicted hardness (XGBoost), residuals histogram, sorted 95% interval bands.
*   **Slide Content:**
    *   **Baseline Synthetic Results:**
        *   Ridge Regression: $R^2 = 0.26$, RMSE = 1.42
        *   Random Forest: $R^2 = 0.42$, RMSE = 1.26
        *   XGBoost: $R^2 = 0.43$, RMSE = 1.25
    *   **Stochastic Model Validation:**
        *   OOF $R^2$ of Mean Model: $0.4332$ | OOF $R^2$ of Boosted Model: $0.4285$
        *   OOF RMSE: $1.2421$ | MAE: $0.9127$
        *   Calibrated scale factor $s^* = 3.5$ yields robust $95\%$ validation coverage of $92.65\%$.
*   **Canva Slide Layout:** Left column: Model comparison table. Right column: Plot showing the calibrated uncertainty bands.

### Slide 11: Results - Domain Shift & Real Minerals Model (Speaker: Devanarayanan)
*   **Visuals:** Domain shift scatter plot showing severe under/overprediction, feature distribution comparison.
*   **Slide Content:**
    *   **Severe Domain Shift Identified:**
        *   Synthetic ensemble evaluated on real minerals drops to $R^2 = -0.3018$ and RMSE rises to $1.9855$.
        *   *Cause:* Synthetic generative models failed to capture the wide physical distribution of real mineral properties and their true correlation structures.
    *   **Real Mineral Training (5-fold CV):**
        *   Ensemble model achieves $R^2 = 0.42$ (RMSE = 1.32) by incorporating structural descriptors.
        *   Specific gravity was identified as the most critical feature.
*   **Canva Slide Layout:** Side-by-side graphs: Left is the negative $R^2$ domain shift; Right is the real-mineral feature importance.

### Slide 12: Results - Crystal Classification, Inverse Design & Live Demo (Speakers: Chandu & Arun)
*   **Visuals:** Crystal classifier confusion matrix, inverse design results.
*   **Slide Content:**
    *   **Crystal System Classifier:**
        *   Achieved cross-validation accuracy of $40.16\%$ (monoclinic majority baseline: $38.80\%$).
    *   **Inverse Design & Physical Limits:**
        *   Genetic algorithm successfully converged to target hardness of $7.0$ (error = 0.0).
        *   *Constraint Discovery:* Explored compositions had very low densities and high weights—mathematically valid but thermodynamically impossible. Highlights the need for phase-stability boundary constraints.
*   **Canva Slide Layout:** Left: Confusion matrix. Right: Live Streamlit Demo video slot.

### Slide 13: Project Limitations & Drawbacks (Speakers: Chandu, Devanarayanan, Arun)
*   **Visuals:** A 4-quadrant grid showing schematic icons for the Polymorph Limit, Microstructural Neglect, Thermodynamic Stability, and Compute Overhead.
*   **Slide Content:**
    *   **The Polymorphism Ceiling:** Composition-only models fail to distinguish polymorphs (e.g., Diamond vs. Graphite) when structural features are missing.
    *   **Exclusion of Microstructure:** Hardness is highly microstructure-dependent (grain size, defects, heat treatments), which composition features cannot capture.
    *   **Thermodynamic Non-Realizability:** Evolved composition features from the Genetic Algorithm are physically impossible due to lack of phase-stability boundaries (e.g., formation energy).
    *   **Small Real-World Database:** Having only 637 real minerals with experimentally measured hardness limits model training and complexity.
    *   **Streamlit Compute Lag:** Real-time calculation of Tree SHAP values inside the app is CPU-intensive and can cause interface latency.
*   **Canva Slide Layout:** 4-quadrant grid with bold labels, icons, and brief bullet points.

### Slide 14: Conclusion & Future Scope (All Members)
*   **Visuals:** Summarized key take-aways in icon grids, future scope bullet list.
*   **Slide Content:**
    *   **Conclusions:**
        *   Tree-based models significantly outperform linear baselines.
        *   Specific gravity and crystal system are primary drivers for mineral hardness.
        *   Generative synthetic datasets exhibit severe domain shifts.
        *   Objectives fully achieved: established unified prediction, uncertainty, classification, and inverse design platform.
    *   **Future Scope:**
        *   Incorporate Graph Neural Networks (GNNs) using crystal structure graphs.
        *   Add thermodynamic stability (e.g., DFT formation energy) to the inverse design fitness function.
*   **Canva Slide Layout:** Two vertical columns: "Conclusions" and "Future Scope".

### Slide 15: Credits & Individual Contributions (All Members)
*   **Visuals:** Table/chart of individual tasks and roles, thank you message.
*   **Slide Content:**
    *   **NVS Chandu:** Data cleaning, outlier removal, baseline models, crystal system classification.
    *   **Devanarayanan V S:** ML pipeline engineering, ensemble models, domain shift analysis, stochastic boosting.
    *   **Arun Barwa:** Real mineral database scraping, formula parser utility, genetic algorithm, Streamlit platform.
*   **Canva Slide Layout:** 3-column team cards containing photos, names, roll numbers, and key contributions.


---

## 3. Professional Presentation Pitch Script

### Slide 1: Project Title Slide
**Time Marker:** 0:00 - 0:30  
**Speakers:** Chandu, Devanarayanan, Arun  

*   **Chandu:** "Good day everyone. We are Group 15, and today we will be presenting our project: *Predicting Mohs Hardness and Crystal System of Minerals Using Machine Learning*. My name is NVS Chandu, and my roll number is MM22B044. I will be presenting the introduction, data preprocessing, and our crystal system classification results."
*   **Devanarayanan:** "Hello, my name is Devanarayanan V S, and my roll number is MM22B025. I worked on the machine learning pipelines, the domain shift analysis, and our proposed stochastic regression model."
*   **Arun:** "Hello, my name is Arun Barwa, and my roll number is MM22B019. I compiled the real minerals database, designed the genetic algorithm for inverse materials design, and deployed our models on the Streamlit platform. Let's begin with the background of the problem, presented by Chandu."

---

### Slide 2: Introduction & Background
**Time Marker:** 0:30 - 1:30  
**Speaker:** Chandu  

*   **Chandu:** "Hardness is one of the most fundamental mechanical properties in materials science and engineering. It is directly related to wear resistance, structural strength, and durability under mechanical load. In mineralogy and geology, the Mohs hardness scale is a classic scratch-resistance ranking from 1 to 10.
    
    However, measuring hardness experimentally is a slow and costly process. It requires cutting and polishing specimens, setting up indentation equipment, and performing microscopic evaluations of the indented area. When trying to discover or screen new materials, evaluating hundreds of candidates in a laboratory is practically impossible. 
    
    Machine learning offers a fast alternative by mapping composition-derived descriptors—such as valence electrons, electronegativity, density, and atomic radii—directly to Mohs hardness, allowing for virtual materials screening."

---

### Slide 3: Problem Statement & Research Gap
**Time Marker:** 1:30 - 2:30  
**Speaker:** Devanarayanan  

*   **Devanarayanan:** "While composition-based machine learning models are widely studied, we identified a critical limitation in current literature. Synthetic datasets—such as those generated by deep generative networks for Kaggle competitions—are widely used because they offer large sample sizes. However, these synthetic datasets lack structural parameters. 
    
    In materials science, crystal structure is the primary driver of hardness. For example, diamond and graphite are compositionally identical, both being pure carbon. Yet, diamond has a Mohs hardness of 10 due to its strong, three-dimensional covalent bonds, while graphite has a hardness of only 1.5 due to weak interlayer van der Waals forces. 
    
    Therefore, any machine learning model trained solely on composition features faces a fundamental accuracy ceiling and cannot distinguish between polymorphs. This brings us to our core research question: how severe is the domain shift when models trained on synthetic composition data are evaluated on real-world minerals, and how can we bridge this gap?"

---

### Slide 4: Motivation and Objectives
**Time Marker:** 2:30 - 3:30  
**Speaker:** Arun  

*   **Arun:** "Our motivation is to build a robust, physically consistent materials informatics workflow that goes beyond simple point predictions on clean datasets. 
    
    To address this, we defined six core objectives:
    First, we wanted to clean the synthetic dataset and train baseline regressors. 
    Second, we wanted to build a probabilistic regressor to quantify the uncertainty of our predictions, which is crucial for safety-critical engineering designs. 
    Third, we set out to compile and clean a real-world mineral database to test the generalizability of our models. 
    Fourth, we aimed to train new structural-aware models by incorporating specific gravity and crystal system data. 
    Fifth, we wanted to build a classifier capable of predicting the crystal system of a mineral from its composition alone. 
    And finally, we wanted to implement a genetic algorithm to perform inverse design—generating composition descriptors for a target hardness value."

---

### Slide 5: Methodology - Data Preprocessing & Feature Engineering
**Time Marker:** 3:30 - 4:30  
**Speaker:** Chandu  

*   **Chandu:** "Our dataset preparation was rigorous. We started with the synthetic Kaggle dataset containing 10,407 samples. In our initial analysis, we discovered 76 rows that contained physically impossible zero values for features like total density and total electrons. We removed these rows.
    
    We then addressed outliers using the Interquartile Range method. Testing a strict 1.5 IQR factor removed almost 20% of the dataset, which degraded model performance. We settled on a 3.0 IQR threshold, removing 1,962 outlier rows and leaving 8,445 clean rows for model training. 
    
    To help our models capture non-linear relationships, we engineered 8 new interaction features. These included physical ratios like the Electron-to-Density ratio, the Covalent-to-van der Waals radius ratio, and squared terms for electronegativity and ionization energy to capture non-linear behaviors."

---

### Slide 6: Methodology - Machine Learning Models (Deterministic Baselines)
**Time Marker:** 4:30 - 5:15  
**Speaker:** Devanarayanan  

*   **Devanarayanan:** "Moving on to our machine learning models. Under Section 2.4 of our report, we trained three deterministic baseline models to predict Mohs hardness from our engineered features. 
    
    First, we established a **Ridge Regression** baseline with L2 regularization using an alpha of 1.0 to check for linear relationships. 
    
    Next, to capture non-linear interactions, we implemented a **Random Forest** regressor, which is a bagging ensemble of 150 decision trees trained on bootstrap samples. 
    
    Finally, we trained an **XGBoost** regressor, which sequentially builds decision trees by optimizing a regularized loss function that penalizes model complexity. 
    
    These baseline models serve as our foundation before moving into probabilistic uncertainty estimation."

### Slide 7: Proposed Stochastic XGBoost Model
**Time Marker:** 5:15 - 6:30  
**Speaker:** Devanarayanan  

*   **Devanarayanan:** "A standard regressor only outputs a single predicted value, but engineering designs require uncertainty estimates. We designed a three-stage Stochastic XGBoost regressor that treats hardness as a normal distribution conditioned on the input features.
    
    First, we generate 34 features, including log-transforms and products, and use GBDT feature importances to select the top 15 most important descriptors. 
    
    Next, we train the **Mean Model**, which is an XGBoost regressor predicting the expected hardness value. 
    
    The residuals of this model are then computed, and we train a second **Residual Correction Model** to predict these errors. The corrected prediction is clipped to the physical Mohs range: $\hat{\mu} = \text{clip}(\hat{\mu}_0 + \hat{r}, 0, 10)$.
    
    For the uncertainty, we train a third **Log-Variance Model** on the logarithm of the squared corrected residuals, which yields a raw standard deviation: $\hat{\sigma}_{\text{raw}} = \sqrt{\exp(\hat{\ell})}$. 
    
    Finally, we calibrate this raw standard deviation using out-of-fold cross-validation validation sets to find a scale factor $s^*$, yielding the final calibrated uncertainty: $\hat{\sigma} = s \hat{\sigma}_{\text{raw}}$. In our notebook, the optimal scale factor was found to be $3.5$."

---

### Slide 8: Methodology - Real Minerals & Crystal Classifier
**Time Marker:** 6:30 - 7:30  
**Speaker:** Chandu  

*   **Chandu:** "To test real-world generalizability, we parsed and compiled a database of 3,112 minerals. Only 637 of these minerals had experimentally measured Mohs hardness values, specific gravity, and crystal system labels. We used this subset to evaluate domain shift and train real mineral models.
    
    To extract features from raw chemical formulas, we wrote a recursive Python parser using regular expressions. The parser splits formulas, parses nested parentheses, and calculates the atomic fractions. For example, for a compound containing elements $E_j$ with atomic fractions $w_j$, it computes the weighted average property and the property range.
    
    Finally, since crystal structure is critical, we mapped the seven crystal systems to an ordinal scale from Triclinic to Cubic, representing a gradient of increasing symmetry."

---

### Slide 9: Methodology - Genetic Algorithm & Streamlit Platform
**Time Marker:** 7:30 - 8:30  
**Speaker:** Arun  

*   **Arun:** "For our inverse materials design, we used the DEAP library to set up a genetic algorithm. The search space is defined by the physical bounds of the 11 elemental descriptors. 
    
    The individual genomes represent candidate composition vectors, and the fitness function minimizes the absolute error between the model's predicted hardness and the user's target hardness. We utilized a population size of 100, a blend crossover operator with a probability of 0.7, a gaussian mutation probability of 0.2, and ran the evolution for 50 generations.
    
    To make our models accessible to materials scientists, we deployed the entire pipeline in an interactive Streamlit application. The dashboard supports formula parsing, prediction gauge displays, uncertainty interval plots, crystal classification, sensitivity sweeps, and interactive inverse design runs."

---

### Slide 10: Results - Synthetic Performance & Stochastic Uncertainty
**Time Marker:** 8:30 - 9:30  
**Speaker:** Devanarayanan  

*   **Devanarayanan:** "Let's review our results. On the synthetic test set, our baseline linear model performed poorly with an $R^2$ of 0.26, confirming the non-linear nature of hardness. The tree-based models performed much better, with Random Forest reaching $R^2 = 0.42$ and XGBoost achieving $R^2 = 0.43$ (RMSE of 1.25).
    
    Our proposed Stochastic XGBoost model gave highly robust results. The mean model achieved an out-of-fold $R^2$ of 0.4332. The boosted ensemble model, which includes the residual correction, gave an out-of-fold $R^2$ of 0.4285. The slight decrease in cross-validation $R^2$ is expected, as the residual model focuses on local error correction.
    
    Crucially, after applying our calibrated scale factor of 3.5, the stochastic model achieved a 95% interval coverage of 92.65% on out-of-fold validation sets, proving that our uncertainty intervals are reliable and highly calibrated."

---

### Slide 11: Results - Domain Shift & Real Minerals Model
**Time Marker:** 9:30 - 10:30  
**Speaker:** Devanarayanan  

*   **Devanarayanan:** "Our most significant finding was the evaluation of synthetic-trained models on real-world minerals. The ensemble model's performance dropped severely: the $R^2$ fell to a negative value of $-0.3018$, and the RMSE rose from 1.25 to 1.9855. This represents a severe domain shift.
    
    By comparing the feature distributions, we found that the generative model used to create the synthetic data restricted the range of features like density and atomic weight to a very narrow band.
    
    To resolve this, we trained new models directly on the real minerals dataset. By incorporating structural features—specific gravity and crystal system—our ensemble model achieved a 5-fold cross-validation $R^2$ of 0.42. Feature importance analysis confirmed that specific gravity, which reflects atomic packing density, is the single most critical predictor of real-world hardness."

---

### Slide 12: Results - Crystal Classification, Inverse Design & Live Demo
**Time Marker:** 10:30 - 11:30  
**Speaker:** Chandu (first part), Arun (second part & demo)  

*   **Chandu:** "For our crystal system classifier, the XGBoost model achieved a cross-validation accuracy of 40.16% compared to the monoclinic majority class baseline of 38.80%. The confusion matrix shows that monoclinic and orthorhombic classes are frequently confused due to overlapping compositional boundaries, representing a promising step in symmetry prediction."
*   **Arun:** "For inverse design, the genetic algorithm successfully found composition vectors that matched a target hardness of 7.0 with zero mathematical error. However, we discovered a key physical limitation: the evolved vectors featured extremely low densities combined with high atomic weights. While mathematically valid under the regressors, these are physically impossible. This taught us that machine learning models must be coupled with thermodynamic phase-stability constraints to perform realistic design.
    
    Let's now demonstrate these capabilities live on our interactive Streamlit platform."  
    *(Arun shares screen showing Streamlit dashboard: inputs a formula like SiO2, shows the parsed elements, the predicted hardness gauge, the crystal system output, a quick sensitivity plot, and triggers a 2-second GA run to generate a compound for hardness 8.0).*

---

### Slide 13: Project Limitations & Drawbacks
**Time Marker:** 11:30 - 12:30  
**Speakers:** Chandu, Devanarayanan, Arun  

*   **Chandu:** "While our models and web platform provide a comprehensive pipeline, it is crucial to discuss the limitations and drawbacks of this project. The most significant limitation is the polymorphism ceiling. Since the synthetic dataset relies purely on chemical composition features, our models cannot distinguish polymorphs. A compound containing pure carbon will receive a single predicted hardness, completely failing to recognize the difference between diamond and graphite. This is a fundamental limitation of composition-only materials informatics."
*   **Devanarayanan:** "Furthermore, Mohs hardness in real engineering applications is not solely a function of chemistry or crystal systems. It is highly dependent on microstructural characteristics, such as grain size refinement, defect density, dislocation networks, and processing history. Our models are trained on raw elemental descriptors and average properties, which completely neglect these microstructural contributions. Additionally, our real-world database is relatively small, with only 637 samples having measured hardness, which limits our ability to apply more complex models without overfitting."
*   **Arun:** "Finally, our inverse materials design using a genetic algorithm highlights a major thermodynamic bottleneck. Without phase-boundary constraints like formation energy, the GA easily exploits the regressor to produce mathematically valid but physically impossible compositions, such as extremely heavy, zero-density compounds. On the software side, executing SHAP explainability on-the-fly inside the Streamlit app is computationally expensive, leading to user interface lags on standard hosting servers. These limitations outline the clear boundaries of our current machine learning system."

---

### Slide 14: Conclusion & Future Scope
**Time Marker:** 12:30 - 13:00  
**Speakers:** Chandu, Devanarayanan, Arun  

*   **Chandu:** "In conclusion, we successfully built and deployed a machine learning platform for Mohs hardness prediction. We showed that tree-based ensembles outperform linear models, and that structural features are vital for real-world generalization."
*   **Devanarayanan:** "We also exposed a major domain shift in generative synthetic datasets, which underscores the importance of evaluating models on real-world experimental data."
*   **Arun:** "Lastly, our inverse design GA showed the limitations of unconstrained models, highlighting the need to include thermodynamic boundaries. For future scope, we plan to apply Graph Neural Networks directly to crystal structures and incorporate DFT-calculated formation energies to restrict the inverse design loop to stable phases."

---

### Slide 15: Credits & Individual Contributions
**Time Marker:** 13:00 - 13:15  
**Speakers:** All  

*   **Chandu:** "Thank you for your time. Here is a summary of our team's contributions. I focused on preprocessing, outlier cleaning, baseline models, and the crystal system classifier."
*   **Devanarayanan:** "I engineered the machine learning pipeline, designed the stochastic boosting model, and conducted the domain shift analysis."
*   **Arun:** "And I scraped the real database, wrote the formula parser, built the genetic algorithm, and deployed the Streamlit application. We welcome any questions. Thank you."


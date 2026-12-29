# Copyright (c) 2026 Freek van den Berg
"""Nederlandstalige HTML-rapportgenerator voor het Wine Quality-project."""

from pathlib import Path
import html
import re
import pandas as pd
import shutil
import tempfile

from html_report_generator import HTMLReportGenerator


class DutchHTMLReportGenerator(HTMLReportGenerator):
    """Genereer een afzonderlijk Nederlandstalig HTML-evaluatierapport."""

    def __init__(self, output_dir="wine_quality_results",
                 report_name="evaluatierapport_nl.html"):
        super().__init__(output_dir=output_dir, report_name=report_name)

    def generate(self, evaluation, dataset):
        # Build the complete report with the same data and figures, then
        # translate the visible report text while preserving HTML and values.
        with tempfile.TemporaryDirectory() as temporary_directory:
            source_generator = HTMLReportGenerator(
                output_dir=temporary_directory,
                report_name="source_report.html"
            )
            source_generator.output_dir = self.output_dir
            source_generator.figure_language = "en"
            # Reuse the English report structure while supplying Dutch
            # dataset-independent introduction and explanatory sections.
            source_generator._add_report_introduction = self._add_report_introduction
            source_generator._add_explanatory_sections = self._add_explanatory_sections
            temporary_report = source_generator.generate(evaluation, dataset)
            document = temporary_report.read_text(encoding="utf-8")

        document = self._replace_confusion_matrix_section(document, evaluation, dataset)

        document = document.replace('<html lang="en">', '<html lang="nl">')
        document = document.replace(
            "<title>Machine Learning - Model Evaluation Report</title>",
            "<title>Machine learning - Modelbeoordelingsrapport</title>"
        )
        document = document.replace(
            "<h1>Machine Learning - Model Evaluation Report</h1>",
            "<h1>Machine learning - Modelbeoordelingsrapport</h1>"
        )
        document = document.replace(
            "<p>Supervised classification and regression model evaluation.</p>",
            "<p>Evaluatie van machine-learningmodellen voor classificatie en regressie.</p>"
        )
        document = document.replace(
            "<footer>Machine Learning Model Evaluation Project</footer>",
            "<footer>Machine-learningproject voor modelbeoordeling</footer>"
        )

        # Navigation labels, section headings, table labels and figure captions.
        translations = {
            "Experiment Overview": "Overzicht van het experiment",
            "Dataset used in this run": "Dataset in deze uitvoering",
            "Target classes": "Doelklassen",
            "Why use both classification and regression?": "Waarom zowel classificatie als regressie gebruiken?",
            "Experiment Overview": "Overzicht van het experiment",
            "Dataset used in this run": "Dataset in deze uitvoering",
            "Target classes": "Doelklassen",
            "Why use both classification and regression?": "Waarom zowel classificatie als regressie gebruiken?",
            "Classification Results": "Classificatieresultaten",
            "Regression Results": "Regressieresultaten",
            "Classification vs Regression": "Classificatie versus regressie",
            "Execution Times": "Uitvoeringstijden",
            "Per-Class Classification Results": "Classificatieresultaten per klasse",
            "Confusion Matrices": "Confusiematrices",
            "Actual vs Predicted Values": "Werkelijke en voorspelde waarden",
            "Figures and Visualizations": "Grafieken en visualisaties",
            "Dataset used in this run": "Dataset in deze uitvoering",
            "Prepared observations": "Voorbewerkte observaties",
            "Input features": "Invoerkenmerken",
            "Held-out test observations": "Afzonderlijke testobservaties",
            "Target classes": "Doelklassen",
            "Experimental workflow": "Experimentele werkwijze",
            "Why use both classification and regression?": "Waarom zowel classificatie als regressie gebruiken?",
            "Train/test split and cross-validation": "Train-/testverdeling en kruisvalidatie",
            "Feature scaling and leakage prevention": "Schalen van kenmerken en voorkomen van datalekken",
            "What the input measurements represent": "Wat de invoermetingen voorstellen",
            "Why model results can differ": "Waarom modelresultaten kunnen verschillen",
            "How to interpret these classification metrics": "Interpretatie van classificatiemaatstaven",
            "How to interpret regression metrics": "Interpretatie van regressiemaatstaven",
            "Comparing the two task formulations": "Vergelijking van beide taakformuleringen",
            "Why per-class results matter": "Waarom resultaten per klasse belangrijk zijn",
            "How to read a confusion matrix": "Een confusiematrix lezen",
            "Reading actual and predicted values": "Werkelijke en voorspelde waarden lezen",
            "What the timing columns mean": "Betekenis van de tijdkolommen",
            "How to Read This Report": "Deze rapportage lezen",
            "How to interpret model rankings": "Modelrangschikkingen interpreteren",
            "Understanding the figures": "De grafieken begrijpen",
            "Limitations and responsible interpretation": "Beperkingen en zorgvuldige interpretatie",
            "Reproducibility": "Reproduceerbaarheid",
            "Classification": "Classificatie",
            "Regression": "Regressie",
            "Model": "Model",
            "Task": "Taak",
            "Type": "Type",
            "Actual": "Werkelijk",
            "Predicted": "Voorspeld",
            "Accuracy": "Nauwkeurigheid",
            "Precision": "Precisie",
            "Recall": "Recall",
            "F1 Weighted": "F1 gewogen",
            "F1 Macro": "F1 macro",
            "MAE": "MAE",
            "RMSE": "RMSE",
            "R2": "R²",
            "Class": "Klasse",
            "Support": "Ondersteuning",
            "CV Execution Time (s)": "Kruisvalidatieduur (s)",
            "CV Mean Fit Time (s)": "Gem. trainingstijd per fold (s)",
            "CV Mean Score Time (s)": "Gem. scoretijd per fold (s)",
            "Fit Execution Time (s)": "Trainingstijd (s)",
            "Predict Execution Time (s)": "Voorspeltijd (s)",
            "Total Execution Time (s)": "Totale uitvoeringstijd (s)",
            "No results available.": "Geen resultaten beschikbaar.",
            "No execution-time data found. Run the updated evaluation module to populate this table.": "Geen gegevens over uitvoeringstijden gevonden. Voer de bijgewerkte evaluatiemodule uit om deze tabel te vullen.",
            "Figures and Visualizations": "Grafieken en visualisaties",
            "Actual vs Predicted": "Werkelijk versus voorspeld",
            "Classification Comparison": "Classificatievergelijking",
            "Regression Comparison": "Regressievergelijking",
            "Classification Feature Importance": "Kenmerkbelang bij classificatie",
            "Regression Feature Importance": "Kenmerkbelang bij regressie",
            "Figures": "Grafieken",
            "Contents": "Inhoud",
            "Observations": "Observaties",
            "Features": "Kenmerken",
            "Test observations": "Testobservaties",
            "Unknown": "Onbekend",
            "No results available.": "Geen resultaten beschikbaar.",
            "What the experiment does": "Wat het experiment doet",
            "Dataset overview": "Overzicht van de dataset",
            "Classification and regression: what is different?": "Classificatie en regressie: wat is het verschil?",
            "How the data split and cross-validation work": "Hoe de gegevensverdeling en kruisvalidatie werken",
            "Feature scaling and data leakage": "Kenmerkschaling en datalekken",
            "Classification metrics": "Classificatiemaatstaven",
            "Regression metrics": "Regressiemaatstaven",
            "Comparing classification and regression fairly": "Classificatie en regressie eerlijk vergelijken",
            "Execution-time measurements": "Metingen van uitvoeringstijden",
            "Actual versus predicted": "Werkelijk versus voorspeld",
            "Classification comparison:": "Classificatievergelijking:",
            "Regression comparison:": "Regressievergelijking:",
            "Confusion matrices:": "Confusiematrices:",
            "Feature importance:": "Kenmerkbelangrijkheid:",
            "Current run:": "Huidige uitvoering:",
            "Accuracy": "Nauwkeurigheid",
            "Weighted precision": "Gewogen precisie",
            "Weighted recall": "Gewogen recall",
            "Weighted F1": "Gewogen F1",
            "Macro F1": "Macro-F1",
            "Mean Absolute Error": "Gemiddelde absolute fout",
            "Root Mean Squared Error": "Wortel uit de gemiddelde kwadratische fout",
            "coefficient of determination": "determinatiecoëfficiënt",
            "Quality": "Kwaliteit",
            "Feature": "Kenmerk",
            "Importance": "Belangrijkheid",
            "Actual quality": "Werkelijke kwaliteit",
            "Predicted quality": "Voorspelde kwaliteit",
            "Predicted value": "Voorspelde waarde",
            "True label": "Werkelijk label",
            "Predicted label": "Voorspeld label",
            "Count": "Aantal",
            "Seconds": "Seconden",
            "Mean": "Gemiddelde",
            "Standard deviation": "Standaarddeviatie",
            "Fold": "Fold",
        }

        # Translate complete explanatory passages and introductory text.
        passages = {
            "This experiment compares machine-learning models that predict red-wine quality from physicochemical measurements. The target variable is <code>quality</code>; the other columns are input features. The project README describes the original UCI dataset as containing 1,599 observations, 11 input features and quality scores from 3 through 8. The counts below describe the data actually prepared in this run.":
            "Dit experiment vergelijkt machine-learningmodellen die de kwaliteit van rode wijn voorspellen op basis van fysisch-chemische metingen. De doelvariabele is <code>quality</code>; de overige kolommen zijn invoerkenmerken. De oorspronkelijke UCI-dataset bevat volgens de projectdocumentatie 1.599 observaties, 11 invoerkenmerken en kwaliteitsscores van 3 tot en met 8. De onderstaande aantallen beschrijven de gegevens die in deze uitvoering daadwerkelijk zijn voorbereid.",
            "Load the UCI red-wine CSV and inspect its structure, data types, missing values and quality distribution.":
            "Laad het CSV-bestand met rode wijn van UCI en inspecteer de structuur, gegevenstypen, ontbrekende waarden en verdeling van de kwaliteitsscores.",
            "Remove incomplete rows, separate the feature matrix <code>X</code> from target vector <code>y</code>, and convert quality scores to integers.":
            "Verwijder onvolledige rijen, splits de kenmerkentabel <code>X</code> af van de doelvector <code>y</code> en zet kwaliteitsscores om naar gehele getallen.",
            "Split the observations into 80% training and 20% test data using <code>random_state=42</code>. Classification uses stratification.":
            "Verdeel de observaties met <code>random_state=42</code> in 80% trainingsgegevens en 20% testgegevens. Bij classificatie wordt gestratificeerd zodat de klassenverdeling zo goed mogelijk behouden blijft.",
            "Run five-fold cross-validation on the training data only: <code>StratifiedKFold</code> for classification and <code>KFold</code> for regression.":
            "Voer uitsluitend op de trainingsgegevens vijfvoudige kruisvalidatie uit: <code>StratifiedKFold</code> voor classificatie en <code>KFold</code> voor regressie.",
            "Fit each estimator on the full training partition and evaluate it on the untouched test partition.":
            "Train elk model op de volledige trainingsset en beoordeel het vervolgens op de onaangeroerde testset.",
            "Save result tables, confusion matrices, visualizations and this report.":
            "Sla resultaatstabellen, confusiematrices, visualisaties en dit rapport op.",
            "Classification treats every quality score as a separate category and predicts one of the known labels. Regression treats quality as a numeric, ordered quantity and predicts a continuous score. Since wine quality is ordinal, the distance between scores matters: predicting 6 instead of 7 is a smaller error than predicting 3 instead of 7. MAE and RMSE capture this distance, while classification metrics show exact-label performance and class-specific behavior.":
            "Bij classificatie wordt iedere kwaliteitsscore als een afzonderlijke categorie behandeld. Het model voorspelt één van de bekende labels. Bij regressie wordt kwaliteit behandeld als een numerieke, geordende variabele en voorspelt het model een continue score. Omdat wijnkwaliteit ordinaal is, is de afstand tussen scores relevant: een voorspelling van 6 in plaats van 7 is een kleinere fout dan een voorspelling van 3 in plaats van 7. MAE en RMSE meten deze afstand; classificatiemaatstaven beschrijven hoe vaak het exacte label wordt voorspeld en hoe het model per klasse presteert.",
            "The held-out test partition is not used to select or fit models during cross-validation. In five-fold cross-validation, the training partition is divided into five parts. Each part is used once for validation while the other four parts are used to fit the model. The mean summarizes performance across folds; the standard deviation describes variation between folds. This gives a view of stability in addition to the single held-out test score.":
            "De afzonderlijke testset wordt niet gebruikt om modellen te selecteren of te trainen tijdens de kruisvalidatie. Bij vijfvoudige kruisvalidatie wordt de trainingsset in vijf delen verdeeld. Elk deel wordt één keer als validatieset gebruikt; de overige vier delen dienen om het model te trainen. Het gemiddelde vat de prestaties over de folds samen. De standaarddeviatie geeft aan hoeveel de resultaten tussen folds variëren. Zo ontstaat naast de ene testscore ook inzicht in de stabiliteit van het model.",
            "Scale-sensitive estimators are wrapped in a scikit-learn <code>Pipeline</code> containing <code>StandardScaler</code>. For each feature, standardization subtracts the training-fold mean and divides by the training-fold standard deviation:":
            "Modellen die gevoelig zijn voor de schaal van kenmerken worden opgenomen in een scikit-learn-<code>Pipeline</code> met <code>StandardScaler</code>. Voor elk kenmerk wordt bij standaardisatie het gemiddelde van de trainingsfold afgetrokken en gedeeld door de standaarddeviatie van die trainingsfold:",
            "Scaling is therefore fitted separately inside each cross-validation training fold, rather than being calculated once using all observations. This helps prevent validation-fold information from leaking into preprocessing. The scaler is fitted again when the final model is trained on the complete training partition. Tree-based estimators are not scaled in this project because decision trees split on feature thresholds and are generally not dependent on comparable numeric feature scales.":
            "De schaling wordt dus afzonderlijk bepaald binnen iedere trainingsfold van de kruisvalidatie, en niet één keer op basis van alle observaties. Dit helpt voorkomen dat informatie uit de validatiefold in de voorbewerking terechtkomt. Wanneer het definitieve model op de volledige trainingsset wordt getraind, wordt de scaler opnieuw aangepast. Boomgebaseerde modellen worden in dit project niet geschaald, omdat beslisbomen op drempelwaarden van kenmerken splitsen en doorgaans niet afhankelijk zijn van vergelijkbare numerieke schalen.",
            "The red-wine dataset contains physicochemical measurements as input variables. These are numeric measurements supplied to the algorithms; the model does not receive a textual tasting note or a human explanation of the wine. The target is the quality score. A model learns statistical relationships between the input columns and scores in the training data. Its predictions are estimates based on those learned patterns, not a guarantee of how a person will judge a particular wine.":
            "De dataset voor rode wijn bevat fysisch-chemische metingen als invoervariabelen. Dit zijn numerieke metingen die aan de algoritmen worden aangeboden; het model ontvangt geen proefnotities of menselijke beschrijving van de wijn. De kwaliteitsscore is de doelvariabele. Het model leert statistische verbanden tussen de invoerkolommen en de scores in de trainingsgegevens. De voorspellingen zijn schattingen op basis van die patronen en vormen geen garantie voor de beoordeling van een individuele wijn door een mens.",
            "Algorithms make different assumptions about the relationship between features and the target. Linear models learn relatively simple weighted relationships; nearest-neighbour methods use similarity between observations; support-vector methods seek decision boundaries or regression functions under their configured kernel; tree-based methods learn successive feature-based splits; ensemble methods combine multiple learners; and neural networks learn layered nonlinear transformations. Consequently, a model can perform well on one metric and less well on another. The report evaluates the configured estimators with their current settings; it does not establish that each algorithm has been individually optimized.":
            "Algoritmen maken verschillende aannames over de relatie tussen kenmerken en de doelvariabele. Lineaire modellen leren relatief eenvoudige gewogen verbanden. Methoden met dichtstbijzijnde buren gebruiken overeenkomsten tussen observaties. Support-vectormethoden zoeken beslissingsgrenzen of regressiefuncties met de ingestelde kernel. Boomgebaseerde methoden leren opeenvolgende splitsingen op basis van kenmerken. Ensemblemethoden combineren meerdere modellen en neurale netwerken leren gelaagde niet-lineaire transformaties. Daardoor kan een model op de ene maatstaf goed en op een andere minder goed presteren. Dit rapport beoordeelt de ingestelde modellen met hun huidige parameters; het bewijst niet dat ieder algoritme afzonderlijk is geoptimaliseerd.",
            "Test-set metrics and cross-validation metrics.":
            "Maatstaven op de testset en resultaten van kruisvalidatie.",
            "MAE and RMSE are computed against the same held-out observations. Classification predictions are integer quality labels; regression predictions remain continuous.":
            "MAE en RMSE worden berekend op dezelfde afzonderlijke testobservaties. Classificatiemodellen voorspellen gehele kwaliteitslabels; regressiemodellen behouden continue voorspellingen.",
            "Predictions from all models on the same held-out test set.":
            "Voorspellingen van alle modellen op dezelfde afzonderlijke testset.",
            "Rows represent actual quality labels; columns represent predictions.":
            "Rijen stellen de werkelijke kwaliteitslabels voor; kolommen stellen de voorspelde labels voor.",
            "Execution times are measured in seconds. CV Execution Time is the wall-clock duration of the complete cross-validation operation. CV Mean Fit Time and CV Mean Score Time are average per-fold timings reported by scikit-learn. Total Execution Time is calculated as cross-validation wall-clock time plus the final full-training-set fit and test-set prediction.":
            "Uitvoeringstijden worden in seconden gemeten. De kruisvalidatieduur is de verstreken kloktijd van de volledige kruisvalidatiebewerking. De gemiddelde trainingstijd en scoretijd zijn gemiddelde tijden per fold zoals gerapporteerd door scikit-learn. De totale uitvoeringstijd is de kruisvalidatieduur plus de training van het definitieve model op de volledige trainingsset en de voorspelling op de testset.",
            "Cross-validation execution time is the wall-clock time for the complete <code>cross_validate</code> call. Mean fit time and mean score time are averages of per-fold measurements returned by scikit-learn. With parallel jobs, fold work may overlap, so the sum of the mean fold timings does not represent the wall-clock duration.":
            "De kruisvalidatieduur is de kloktijd van de volledige aanroep van <code>cross_validate</code>. De gemiddelde trainingstijd en scoretijd zijn gemiddelden van de metingen per fold die scikit-learn teruggeeft. Bij parallelle uitvoering kunnen folds elkaar overlappen. De som van gemiddelde foldtijden is daarom niet gelijk aan de verstreken kloktijd.",
            "Final fit time is measured separately after cross-validation, when a fresh cloned estimator is fitted on all training observations. Prediction time is measured for predictions on the held-out test partition. These timings do not include every activity in the complete application, such as initial data loading, report generation, plotting or writing all CSV files. They should be used to compare models within this run rather than as guaranteed production response times.":
            "De definitieve trainingstijd wordt na de kruisvalidatie afzonderlijk gemeten. Daarbij wordt een nieuwe kopie van het model getraind op alle trainingsobservaties. De voorspeltijd wordt gemeten voor voorspellingen op de afzonderlijke testset. Deze tijden omvatten niet alle activiteiten van de toepassing, zoals het laden van de gegevens, het genereren van het rapport, het maken van grafieken of het schrijven van CSV-bestanden. Gebruik ze om modellen binnen deze uitvoering te vergelijken, niet als gegarandeerde responstijden in productie.",
            "The diagonal cells represent correct classifications. Off-diagonal cells indicate which actual quality labels were predicted as other labels. Read rows as actual classes and columns as predicted classes.":
            "De cellen op de hoofddiagonaal stellen correcte classificaties voor. Cellen buiten de diagonaal tonen welke werkelijke kwaliteitslabels als andere labels zijn voorspeld. Lees de rijen als werkelijke klassen en de kolommen als voorspelde klassen.",
            "Each point represents a held-out test observation. The horizontal axis is the actual quality and the vertical axis is the predicted quality. The dashed diagonal represents perfect predictions (ŷ = y). Points close to the line have small errors; points farther away have larger errors.":
            "Elk punt stelt een observatie uit de afzonderlijke testset voor. De horizontale as toont de werkelijke kwaliteit en de verticale as de voorspelde kwaliteit. De gestreepte diagonaal stelt perfecte voorspellingen voor (ŷ = y). Punten dicht bij de lijn hebben kleine fouten; punten verder van de lijn hebben grotere fouten.",
            "This chart compares weighted F1 across classifiers. Longer bars indicate higher weighted F1 and therefore a better balance of precision and recall, weighted by class support. Check macro F1 and per-class results too, because weighted F1 can hide weak minority-class results.":
            "Deze grafiek vergelijkt de gewogen F1-score van classificatiemodellen. Langere balken betekenen een hogere gewogen F1-score en daarmee een betere balans tussen precisie en recall, gewogen naar de omvang van de klassen. Bekijk ook macro-F1 en de resultaten per klasse, omdat gewogen F1 zwakke prestaties op kleine klassen kan verbergen.",
            "This chart compares MAE and RMSE for regressors. Shorter bars indicate smaller errors. RMSE is more sensitive to large errors than MAE; a model with a relatively larger RMSE may make occasional larger mistakes.":
            "Deze grafiek vergelijkt MAE en RMSE van regressiemodellen. Kortere balken wijzen op kleinere fouten. RMSE is gevoeliger voor grote fouten dan MAE. Een model met een relatief hogere RMSE kan af en toe grotere voorspelfouten maken.",
            "Points close to the line have small errors; points farther away have larger errors.":
            "Punten dicht bij de lijn hebben kleine fouten; punten verder van de lijn hebben grotere fouten.",
            "Longer bars indicate larger values of the fitted Random Forest estimator's feature-importance measure. This describes how the fitted model uses features; it does not prove that a feature causes wine quality to change. Correlated features can also share or distort importance.":
            "Langere balken geven hogere waarden aan voor de kenmerkbelangrijkheid van het getrainde Random Forest-model. Dit beschrijft hoe het model kenmerken gebruikt; het bewijst niet dat een kenmerk een verandering in wijnkwaliteit veroorzaakt. Onderling gecorreleerde kenmerken kunnen de belangrijkheid bovendien verdelen of vertekenen.",
            "Each classifier predicts one discrete quality label. Accuracy is the fraction of exact matches. Precision asks how many predictions assigned to a class were correct; recall asks how many actual members of a class were found. Weighted averages weight each class by its number of test observations, while macro F1 gives every class equal weight.":
            "Elke classifier voorspelt één afzonderlijk kwaliteitslabel. Nauwkeurigheid is het aandeel exacte overeenkomsten. Precisie geeft aan welk deel van de voorspellingen voor een klasse correct was; recall geeft aan welk deel van de werkelijke observaties van een klasse is gevonden. Bij gewogen gemiddelden telt iedere klasse mee naar verhouding van het aantal testobservaties; bij macro-F1 telt iedere klasse even zwaar.",
            "Here TP, FP and FN mean true positives, false positives and false negatives for a particular class; n<sub>k</sub> is the support of class k, N is the total number of observations and K is the number of classes. Higher values are generally better. A large gap between weighted and macro F1 can indicate that performance differs between frequent and infrequent classes. Cross-validation means and standard deviations describe performance variation across the five training folds.":
            "Hier staan TP, FP en FN voor respectievelijk true positives, false positives en false negatives voor een bepaalde klasse. n<sub>k</sub> is het aantal observaties van klasse k, N is het totale aantal observaties en K is het aantal klassen. Hogere waarden zijn doorgaans beter. Een groot verschil tussen gewogen F1 en macro-F1 kan erop wijzen dat de prestaties verschillen tussen veelvoorkomende en zeldzame klassen. De gemiddelden en standaarddeviaties van de kruisvalidatie beschrijven de variatie in prestaties over de vijf trainingsfolds.",
            "A regressor predicts a continuous quality score. MAE is the average absolute distance between prediction and actual score. RMSE also measures error in quality-score points, but penalizes large errors more strongly. R² compares the model with a baseline that always predicts the mean target value.":
            "Een regressiemodel voorspelt een continue kwaliteitsscore. MAE is de gemiddelde absolute afstand tussen de voorspelling en de werkelijke score. RMSE meet de fout eveneens in kwaliteitspunten, maar bestraft grote fouten sterker. R² vergelijkt het model met een basisvoorspelling die altijd het gemiddelde van de doelvariabele voorspelt.",
            "In these formulas, y is the actual score, ŷ is the prediction, ȳ is the mean actual score and N is the number of observations. Lower MAE and RMSE are better; higher R² is better. MAE gives every absolute prediction error a linear contribution. If one prediction is wrong by four quality points, its contribution to the absolute-error sum is four. RMSE squares each error before averaging, so a four-point error contributes sixteen to the squared-error sum before the square root is applied. This makes RMSE more sensitive to occasional large mistakes.":
            "In deze formules is y de werkelijke score, ŷ de voorspelling, ȳ het gemiddelde van de werkelijke scores en N het aantal observaties. Lagere MAE- en RMSE-waarden zijn beter; een hogere R² is beter. Bij MAE telt iedere absolute voorspellingsfout lineair mee. Als één voorspelling vier kwaliteitspunten afwijkt, is de bijdrage aan de som van absolute fouten vier. Bij RMSE wordt iedere fout eerst gekwadrateerd en daarna gemiddeld. Een fout van vier punten draagt daardoor zestien bij aan de som van gekwadrateerde fouten, voordat de wortel wordt genomen. Hierdoor is RMSE gevoeliger voor incidentele grote fouten.",
            "MAE can be read directly in quality-score points. For example, an MAE of 0.5 means that the average absolute difference between predicted and actual scores is half a quality point on this test set. It does not mean that every prediction is within half a point: some errors may be larger and others smaller. RMSE is also expressed in quality-score points after taking the square root.":
            "MAE kan rechtstreeks worden gelezen in kwaliteitspunten. Een MAE van 0,5 betekent bijvoorbeeld dat het gemiddelde absolute verschil tussen voorspelde en werkelijke scores op deze testset een half kwaliteitspunt bedraagt. Dit betekent niet dat iedere voorspelling minder dan een half punt afwijkt: sommige fouten kunnen groter zijn en andere kleiner. Ook RMSE wordt na het nemen van de wortel uitgedrukt in kwaliteitspunten.",
            "R² compares the model's squared errors with the squared errors from using the mean actual target as a constant prediction. An R² of 1 represents perfect predictions. An R² of 0 means the model is no better than that mean baseline in squared-error terms on the evaluated data. A negative R² means it is worse than the baseline. R² is not the percentage of predictions that are correct, and it can be negative on held-out data.":
            "R² vergelijkt de gekwadrateerde fouten van het model met de fouten die ontstaan wanneer steeds het gemiddelde van de werkelijke doelwaarden wordt voorspeld. Een R² van 1 staat voor perfecte voorspellingen. Een R² van 0 betekent dat het model op de beoordeelde gegevens niet beter presteert dan deze gemiddelde basisvoorspelling, gemeten met gekwadrateerde fouten. Een negatieve R² betekent dat het model slechter presteert dan de basisvoorspelling. R² is niet het percentage correcte voorspellingen en kan op afzonderlijke testgegevens negatief zijn.",
            "Regression predictions are not rounded before these metrics are computed. A predicted value such as 6.4 is compared directly with an actual integer score such as 7, giving an absolute error of 0.6. Rounding would change the evaluation question and could hide useful information in the continuous prediction.":
            "Regressievoorspellingen worden niet afgerond voordat deze maatstaven worden berekend. Een voorspelde waarde zoals 6,4 wordt rechtstreeks vergeleken met een werkelijke gehele score zoals 7. De absolute fout is dan 0,6. Afronden zou de evaluatievraag veranderen en kan nuttige informatie uit de continue voorspelling verbergen.",
            "Cross-validation MAE and RMSE are reported as positive error values. The underlying scikit-learn scorers return negative values because its model-selection convention treats larger scores as better; the evaluation code reverses the sign when displaying the mean. The reported standard deviations are unchanged by this sign reversal.":
            "MAE en RMSE uit de kruisvalidatie worden als positieve foutwaarden weergegeven. De onderliggende scorers van scikit-learn geven negatieve waarden terug, omdat de modelselectieconventie hogere scores als beter beschouwt. De evaluatiecode keert het teken om bij het weergeven van het gemiddelde. De gerapporteerde standaarddeviaties veranderen niet door deze tekenomkering.",
            "Both task types are scored against the same held-out observations. Classifier outputs are integer labels; regression outputs remain continuous. This makes the numerical error comparison consistent in terms of the observations, but the predictions still have different semantics.":
            "Beide taaktypen worden beoordeeld op dezelfde afzonderlijke testobservaties. Classificatiemodellen geven gehele labels als uitvoer; regressiemodellen behouden continue waarden. Daardoor is de numerieke vergelijking van fouten gebaseerd op dezelfde observaties, maar hebben de voorspellingen nog steeds een verschillende betekenis.",
            "For a classifier, the predicted class is used directly as an integer quality score. For a regressor, a value such as 6.4 is compared directly with the actual score; it is not rounded to 6. Consider this table together with weighted/macro F1 and the confusion matrices when comparing model behavior.":
            "Bij een classifier wordt de voorspelde klasse rechtstreeks gebruikt als gehele kwaliteitsscore. Bij een regressiemodel wordt een waarde zoals 6,4 rechtstreeks met de werkelijke score vergeleken; deze wordt niet afgerond naar 6. Bekijk deze tabel samen met gewogen F1, macro-F1 en de confusiematrices om het gedrag van de modellen te vergelijken.",
            "Each row is one quality class. Support is the number of actual test observations belonging to that class. Precision, recall and F1 summarize the classifier's behavior for that class. A class with low support has fewer test examples, so its metrics can change substantially when only a small number of predictions differ.":
            "Iedere rij vertegenwoordigt één kwaliteitsklasse. Support is het aantal werkelijke testobservaties dat tot die klasse behoort. Precisie, recall en F1 vatten het gedrag van de classifier voor die klasse samen. Een klasse met een lage support heeft minder testvoorbeelden; daardoor kunnen de maatstaven sterk veranderen wanneer slechts enkele voorspellingen anders uitvallen.",
            "The diagonal cells represent correct classifications. Off-diagonal cells indicate which actual quality labels were predicted as other labels. Read rows as actual classes and columns as predicted classes.":
            "De cellen op de hoofddiagonaal stellen correcte classificaties voor. Cellen buiten de diagonaal tonen welke werkelijke kwaliteitslabels als andere labels zijn voorspeld. Lees de rijen als werkelijke klassen en de kolommen als voorspelde klassen.",
            "Each point represents a held-out test observation. The horizontal axis is the actual quality and the vertical axis is the predicted quality. The dashed diagonal represents perfect predictions (ŷ = y). Points close to the line have small errors; points farther away have larger errors.":
            "Elk punt stelt een observatie uit de afzonderlijke testset voor. De horizontale as toont de werkelijke kwaliteit en de verticale as de voorspelde kwaliteit. De gestreepte diagonaal stelt perfecte voorspellingen voor (ŷ = y). Punten dicht bij de lijn hebben kleine fouten; punten verder van de lijn hebben grotere fouten.",
        }

        # Complete translations for the additional detailed explanations in the
        # English report. These are deliberately kept as full passages so that
        # the Dutch report retains the same depth instead of only translating
        # headings and short labels.
        extra_passages = {
            "This report compares machine-learning approaches for predicting the quality score of red wine from physicochemical measurements. It contains two different formulations of the prediction task: classification and regression. The results are based on the same prepared dataset and the same held-out test observations, which makes their numerical prediction errors easier to compare.":
            "Dit rapport vergelijkt machine-learningmethoden die de kwaliteitsscore van rode wijn voorspellen op basis van fysisch-chemische metingen. Het bevat twee verschillende formuleringen van de voorspeltaak: classificatie en regressie. De resultaten zijn gebaseerd op dezelfde voorbereide dataset en dezelfde afzonderlijke testobservaties. Daardoor kunnen de numerieke voorspellingsfouten beter met elkaar worden vergeleken.",
            "The project README describes the source dataset as containing 1,599 red-wine observations, 11 physicochemical input features and integer quality scores from 3 through 8. The report header shows the number of observations and features actually available after the project's preparation step, together with the number of test observations. These displayed counts should be used when interpreting the current run.":
            "Het README-bestand van het project beschrijft de brondataset als een verzameling van 1.599 observaties van rode wijn, 11 fysisch-chemische invoerkenmerken en gehele kwaliteitsscores van 3 tot en met 8. De rapportkop toont het aantal observaties en kenmerken dat na de gegevensvoorbereiding daadwerkelijk beschikbaar is, samen met het aantal testobservaties. Gebruik deze weergegeven aantallen bij de interpretatie van de huidige uitvoering.",
            "The model receives the physicochemical feature columns as inputs. The <code>quality</code> column is the value being predicted. The report does not establish that any individual feature causes a particular quality score; predictive association should not be interpreted as causation.":
            "Het model ontvangt de kolommen met fysisch-chemische kenmerken als invoer. De kolom <code>quality</code> bevat de waarde die wordt voorspeld. Dit rapport toont niet aan dat een afzonderlijk kenmerk een bepaalde kwaliteitsscore veroorzaakt. Een voorspellend verband mag niet worden opgevat als een oorzakelijk verband.",
            "<strong>Classification</strong> treats each quality score as a separate class. A classifier returns one of the quality labels seen in the training data. This is a natural way to ask, “Which quality category does this wine belong to?” Classification metrics such as accuracy, precision, recall and F1 describe how well the predicted labels match the actual labels.":
            "<strong>Classificatie</strong> behandelt iedere kwaliteitsscore als een afzonderlijke klasse. Een classifier geeft een van de kwaliteitslabels uit de trainingsgegevens terug. Dit sluit aan bij de vraag: ‘Tot welke kwaliteitscategorie behoort deze wijn?’ Classificatiemaatstaven zoals nauwkeurigheid, precisie, recall en F1 beschrijven hoe goed de voorspelde labels overeenkomen met de werkelijke labels.",
            "<strong>Regression</strong> treats quality as a numeric target. A regressor returns a continuous numerical prediction, which may fall between integer quality labels. Regression metrics such as MAE, RMSE and R² describe the numerical distance between predictions and actual scores.":
            "<strong>Regressie</strong> behandelt kwaliteit als een numerieke doelvariabele. Een regressiemodel geeft een continue numerieke voorspelling terug, die tussen gehele kwaliteitslabels kan liggen. Regressiemaatstaven zoals MAE, RMSE en R² beschrijven de numerieke afstand tussen voorspellingen en werkelijke scores.",
            "Quality scores are ordered: predicting 6 when the actual score is 7 is a smaller error than predicting 3. MAE and RMSE reflect this ordering, unlike plain accuracy. However, the two task types still produce different kinds of outputs: classifiers predict discrete labels, while regressors predict continuous values.":
            "Kwaliteitsscores hebben een vaste volgorde: een voorspelling van 6 bij een werkelijke score van 7 is een kleinere fout dan een voorspelling van 3. MAE en RMSE houden rekening met deze afstand, in tegenstelling tot gewone nauwkeurigheid. De twee taaktypen leveren echter verschillende soorten uitvoer op: classifiers voorspellen afzonderlijke labels, terwijl regressiemodellen continue waarden voorspellen.",
            "The test partition is held out from cross-validation and is used for the final test-set metrics. Cross-validation is run only on the training partition. In five-fold cross-validation, the training data is divided into five folds; each fold is used as a validation fold while the remaining folds are used to fit the model. The reported cross-validation mean summarizes performance across folds, while the standard deviation indicates how much the fold scores varied.":
            "De testverzameling blijft buiten de kruisvalidatie en wordt gebruikt voor de uiteindelijke testresultaten. De kruisvalidatie wordt uitsluitend uitgevoerd op de trainingsverzameling. Bij vijfvoudige kruisvalidatie wordt de trainingsdata verdeeld in vijf delen, oftewel folds. Elk deel wordt één keer als validatiedeel gebruikt; de overige delen worden gebruikt om het model te trainen. Het gerapporteerde kruisvalidatiegemiddelde vat de prestaties over de folds samen. De standaarddeviatie geeft aan hoeveel de scores tussen de folds varieerden.",
            "Classification uses <code>StratifiedKFold</code>, which aims to preserve class proportions in each fold. Regression uses ordinary <code>KFold</code>. Both use shuffling and the configured random state. Cross-validation results are useful for assessing consistency on the training data; the held-out test results provide a separate final evaluation.":
            "Voor classificatie wordt <code>StratifiedKFold</code> gebruikt. Deze methode probeert de verhoudingen tussen de klassen in iedere fold te behouden. Voor regressie wordt de gewone <code>KFold</code>-methode gebruikt. Beide methoden schudden de gegevens en gebruiken de ingestelde toevalsseed. De kruisvalidatieresultaten zijn nuttig om de consistentie op de trainingsgegevens te beoordelen; de afzonderlijke testresultaten vormen een onafhankelijke eindevaluatie.",
            "Some algorithms are sensitive to the scale of their input features. For those estimators, the project places <code>StandardScaler</code> and the estimator together in a scikit-learn pipeline. Because the pipeline is evaluated inside cross-validation, the scaler is fitted on each fold's training portion rather than on the entire dataset before splitting. This helps prevent information from a validation fold leaking into the scaling step. Tree-based estimators are used without standard scaling in this project.":
            "Sommige algoritmen zijn gevoelig voor de schaal van hun invoerkenmerken. Voor deze modellen plaatst het project <code>StandardScaler</code> en het model samen in een scikit-learn-pipeline. Omdat de pipeline binnen de kruisvalidatie wordt geëvalueerd, wordt de scaler telkens alleen op het trainingsgedeelte van de betreffende fold aangepast. Dit gebeurt dus niet vooraf op de volledige dataset. Zo wordt voorkomen dat informatie uit een validatiefold doorsijpelt naar de schalingsstap. Boomgebaseerde modellen worden in dit project zonder standaardschaling gebruikt.",
            "Weighted metrics are influenced more by classes with more observations. Macro F1 gives rare and frequent classes equal weight, so a gap between weighted F1 and macro F1 can be a useful signal that performance differs across classes. Inspect the per-class table and confusion matrices to see where those differences occur.":
            "Gewogen maatstaven worden sterker beïnvloed door klassen met veel observaties. Bij macro-F1 krijgen zeldzame en veelvoorkomende klassen hetzelfde gewicht. Een verschil tussen gewogen F1 en macro-F1 kan daarom erop wijzen dat de prestaties per klasse uiteenlopen. Bekijk de tabel met resultaten per klasse en de confusiematrices om te zien waar die verschillen optreden.",
            "For MAE and RMSE, lower values indicate smaller prediction errors. For R², higher values indicate a better fit relative to the baseline.":
            "Voor MAE en RMSE wijzen lagere waarden op kleinere voorspellingsfouten. Voor R² wijzen hogere waarden op een betere overeenkomst ten opzichte van de basisvoorspelling.",
            "The combined comparison table reports MAE and RMSE for both task types on the same held-out observations. For classifiers, the predicted class labels are integer quality scores. For regressors, the continuous predictions are retained: they are <strong>not rounded</strong> before MAE and RMSE are calculated. Therefore, a regression prediction such as 6.4 is compared directly with the actual score rather than first being converted to an integer.":
            "De gecombineerde vergelijkingstabel toont MAE en RMSE voor beide taaktypen op dezelfde afzonderlijke testobservaties. Bij classifiers zijn de voorspelde klasselabels gehele kwaliteitsscores. Bij regressiemodellen blijven de voorspellingen continu: ze worden <strong>niet afgerond</strong> voordat MAE en RMSE worden berekend. Een regressievoorspelling van bijvoorbeeld 6,4 wordt daarom rechtstreeks vergeleken met de werkelijke score en niet eerst omgezet naar een geheel getal.",
            "This comparison is useful for understanding numerical error, but it does not make classification and regression identical tasks. Consider the classification metrics, per-class results and confusion matrices as well as the combined error table when drawing conclusions.":
            "Deze vergelijking helpt om numerieke fouten te begrijpen, maar maakt classificatie en regressie niet tot dezelfde taak. Betrek bij conclusies naast de gecombineerde foutentabel ook de classificatiemaatstaven, de resultaten per klasse en de confusiematrices.",
            "The execution-time table separates the wall-clock time for the complete cross-validation operation from the average fit and scoring times reported by scikit-learn for individual folds. It also reports the time for fitting the final model on the full training partition and predicting the test partition. Total Execution Time is calculated as cross-validation wall-clock time plus final fit time plus test prediction time.":
            "De tabel met uitvoeringstijden maakt onderscheid tussen de totale verstreken tijd van de kruisvalidatie en de gemiddelde trainings- en scoretijden per fold die scikit-learn rapporteert. Ook wordt de tijd getoond die nodig is om het uiteindelijke model op de volledige trainingsverzameling te trainen en voorspellingen voor de testverzameling te maken. De totale uitvoeringstijd is de som van de verstreken kruisvalidatietijd, de uiteindelijke trainingstijd en de voorspeltijd op de testgegevens.",
            "Execution times can depend on the machine, available CPU resources, software versions and parallel execution. They should therefore be treated as measurements from this run, not as universal speed guarantees. The cross-validation wall-clock duration and the mean per-fold timings describe different measurements and should not be added together as if they were the same quantity.":
            "Uitvoeringstijden zijn afhankelijk van de computer, beschikbare CPU-capaciteit, softwareversies en parallelle uitvoering. Beschouw ze daarom als metingen van deze specifieke uitvoering en niet als universele snelheidswaarborgen. De totale verstreken kruisvalidatietijd en de gemiddelde tijden per fold zijn verschillende metingen. Ze mogen niet bij elkaar worden opgeteld alsof ze dezelfde grootheid vertegenwoordigen.",
            "There is no single metric that captures every aspect of model quality. For classification, use weighted F1 alongside accuracy, macro F1, per-class metrics and confusion matrices. For regression, use MAE and RMSE together, and consider R² for context. Compare cross-validation summaries with test-set performance: a large difference may indicate that performance is sensitive to the particular data split, although it does not by itself identify the reason.":
            "Er bestaat geen enkele maatstaf die alle aspecten van modelkwaliteit weergeeft. Gebruik voor classificatie gewogen F1 in combinatie met nauwkeurigheid, macro-F1, maatstaven per klasse en confusiematrices. Gebruik voor regressie MAE en RMSE samen en bekijk R² als aanvullende context. Vergelijk de samenvattingen van de kruisvalidatie met de prestaties op de testset. Een groot verschil kan erop wijzen dat de prestaties gevoelig zijn voor de gekozen gegevensverdeling, maar verklaart op zichzelf niet waardoor dat komt.",
            "When comparing models, also consider execution time and whether the model's prediction behavior is appropriate for the intended use. A model with the smallest numerical error is not automatically the best choice for every application.":
            "Houd bij het vergelijken van modellen ook rekening met de uitvoeringstijd en met de vraag of het voorspelgedrag geschikt is voor het beoogde gebruik. Een model met de kleinste numerieke fout is niet automatisch voor iedere toepassing de beste keuze.",
            "The project configures a fixed random state of 42 for the train/test split, cross-validation shuffling and stochastic estimators where applicable. Reproducibility can still depend on package versions and execution environment. The README suggests recording installed package versions with <code>pip freeze &gt; environment.txt</code>.":
            "Het project gebruikt waar van toepassing een vaste toevalsseed van 42 voor de train-/testverdeling, het schudden bij kruisvalidatie en stochastische modellen. Reproduceerbaarheid kan desondanks afhangen van pakketversies en de uitvoeringsomgeving. Het README-bestand adviseert om geïnstalleerde pakketversies vast te leggen met <code>pip freeze &gt; environment.txt</code>.",
            "Each row corresponds to one held-out test observation. The Actual column contains the true quality score; the other columns contain each model's prediction for that same observation. Classifier columns contain discrete labels, while regressor columns may contain decimal values. Large absolute differences indicate larger individual prediction errors.":
            "Iedere rij komt overeen met één observatie uit de afzonderlijke testset. De kolom Werkelijk bevat de echte kwaliteitsscore; de overige kolommen bevatten de voorspelling van ieder model voor dezelfde observatie. Kolommen van classifiers bevatten afzonderlijke labels, terwijl kolommen van regressiemodellen decimale waarden kunnen bevatten. Grote absolute verschillen wijzen op grotere individuele voorspellingsfouten.",
            "Use this table to inspect individual examples; use aggregate metrics above to summarize performance over the full test set. The row order is the order of the held-out test observations and does not imply a ranking or time sequence. A useful manual inspection is to identify observations where models disagree, then compare the size and direction of their errors. This can reveal whether a model tends to overpredict or underpredict particular quality scores.":
            "Gebruik deze tabel om afzonderlijke voorbeelden te bekijken; gebruik de samengevatte maatstaven hierboven om de prestaties over de volledige testset te beoordelen. De rijvolgorde is gelijk aan de volgorde van de afzonderlijke testobservaties en geeft geen rangschikking of tijdsvolgorde aan. Een nuttige handmatige controle is om observaties te zoeken waarbij modellen van elkaar verschillen en vervolgens de grootte en richting van hun fouten te vergelijken. Zo kan zichtbaar worden of een model bepaalde kwaliteitsscores meestal te hoog of te laag voorspelt.",
            "Each cell counts observations with the row's actual class and the column's predicted class. Correct predictions lie on the main diagonal. Off-diagonal cells show the direction and frequency of class confusion. For example, a count in row 7 and column 6 represents wines whose actual quality was 7 but which the model predicted as 6.":
            "Iedere cel telt het aantal observaties met de werkelijke klasse uit de betreffende rij en de voorspelde klasse uit de betreffende kolom. Correcte voorspellingen staan op de hoofddiagonaal. Cellen buiten de diagonaal tonen in welke richting en hoe vaak klassen met elkaar worden verward. Een aantal in rij 7 en kolom 6 staat bijvoorbeeld voor wijnen met een werkelijke kwaliteit van 7 die door het model als 6 zijn voorspeld.",
            "Cij is the count in actual-class row i and predicted-class column j. Row totals are actual class support; column totals are the number of predictions assigned to each class. A row with many values outside the diagonal indicates that the model often fails to recognize that actual class. A column with many off-diagonal values indicates that the model frequently assigns other actual classes to that predicted label.":
            "Cᵢⱼ is het aantal observaties in rij i van de werkelijke klasse en kolom j van de voorspelde klasse. Rijt totalen geven de werkelijke aantallen per klasse weer; kolomtotalen tonen hoe vaak iedere klasse is voorspeld. Een rij met veel waarden buiten de diagonaal geeft aan dat het model de betreffende werkelijke klasse vaak niet herkent. Een kolom met veel waarden buiten de diagonaal betekent dat het model andere werkelijke klassen regelmatig aan dat voorspelde label toewijst.",
            "Because quality labels are ordered, it is useful to distinguish nearby confusions from distant confusions. Confusing quality 6 with 7 is different in magnitude from confusing 6 with 3. The matrix makes these patterns visible, while MAE and RMSE summarize the numerical distance. A confusion matrix contains counts, not percentages; compare row totals before concluding that one class has a higher error rate.":
            "Omdat kwaliteitslabels een vaste volgorde hebben, is het nuttig onderscheid te maken tussen verwarring met een nabijgelegen klasse en verwarring met een verafgelegen klasse. Een verwisseling van kwaliteit 6 met 7 verschilt qua omvang van een verwisseling van 6 met 3. De matrix maakt deze patronen zichtbaar, terwijl MAE en RMSE de numerieke afstand samenvatten. Een confusiematrix bevat aantallen en geen percentages. Vergelijk daarom de rijtotalen voordat je concludeert dat een klasse een hoger foutenpercentage heeft.",
            "These figures visualize model comparisons and diagnostic information. Use the captions and explanations below each figure to understand what is plotted and which direction indicates better performance.":
            "Deze grafieken visualiseren modelvergelijkingen en diagnostische informatie. Gebruik de bijschriften en toelichtingen onder iedere grafiek om te begrijpen wat wordt weergegeven en welke richting op betere prestaties wijst.",
            "This chart compares weighted F1 across classifiers. Longer bars indicate higher weighted F1 and therefore a better balance of precision and recall, weighted by class support. Check macro F1 and per-class results too, because weighted F1 can hide weak minority-class results.":
            "Deze grafiek vergelijkt de gewogen F1-score van de classifiers. Langere balken duiden op een hogere gewogen F1-score en daarmee op een betere balans tussen precisie en recall, waarbij rekening wordt gehouden met het aantal observaties per klasse. Bekijk ook macro-F1 en de resultaten per klasse, omdat gewogen F1 zwakke prestaties op minderheidklassen kan verhullen.",
            "This chart compares MAE and RMSE for regressors. Shorter bars indicate smaller errors. RMSE is more sensitive to large errors than MAE; a model with a relatively larger RMSE may make occasional larger mistakes.":
            "Deze grafiek vergelijkt MAE en RMSE van de regressiemodellen. Kortere balken duiden op kleinere fouten. RMSE is gevoeliger voor grote fouten dan MAE. Een model met een relatief hoge RMSE kan af en toe grotere missers maken.",
            "Each point represents a held-out test observation. The horizontal axis is the actual quality and the vertical axis is the predicted quality. The dashed diagonal represents perfect predictions (ŷ = y). Points close to the line have small errors; points farther away have larger errors.":
            "Ieder punt vertegenwoordigt een observatie uit de afzonderlijke testset. De horizontale as toont de werkelijke kwaliteit en de verticale as de voorspelde kwaliteit. De gestreepte diagonaal staat voor perfecte voorspellingen (ŷ = y). Punten dicht bij de lijn hebben kleine fouten; punten die verder van de lijn liggen, hebben grotere fouten.",
            "The diagonal cells represent correct classifications. Off-diagonal cells indicate which actual quality labels were predicted as other labels. Read rows as actual classes and columns as predicted classes.":
            "De cellen op de diagonaal vertegenwoordigen correcte classificaties. Cellen buiten de diagonaal laten zien welke werkelijke kwaliteitslabels als andere labels zijn voorspeld. Lees de rijen als werkelijke klassen en de kolommen als voorspelde klassen.",
            "Longer bars indicate larger values of the fitted Random Forest estimator's feature-importance measure. This describes how the fitted model uses features; it does not prove that a feature causes wine quality to change. Correlated features can also share or distort importance.":
            "Langere balken geven hogere waarden weer van de kenmerkbelangrijkheidsmaatstaf van het getrainde Random Forest-model. Dit beschrijft hoe het getrainde model kenmerken gebruikt; het bewijst niet dat een kenmerk de wijnkwaliteit veroorzaakt of verandert. Onderling gecorreleerde kenmerken kunnen de belangrijkheid bovendien delen of vertekenen.",
            "Use this visualization together with the corresponding metric tables. A plot is a compact view of the measured results, not a substitute for checking the underlying metrics.":
            "Gebruik deze visualisatie samen met de bijbehorende tabellen met maatstaven. Een grafiek geeft de gemeten resultaten beknopt weer, maar vervangt niet de controle van de onderliggende maatstaven.",
            "Execution times are measured in seconds. CV Execution Time is the wall-clock duration of the complete cross-validation operation. CV Mean Fit Time and CV Mean Score Time are average per-fold timings reported by scikit-learn. Total Execution Time is calculated as cross-validation wall-clock time plus the final full-training-set fit and test-set prediction.":
            "Uitvoeringstijden worden gemeten in seconden. CV Execution Time is de totale verstreken tijd van de volledige kruisvalidatiebewerking. CV Mean Fit Time en CV Mean Score Time zijn de gemiddelde trainingstijd en scoretijd per fold, zoals gerapporteerd door scikit-learn. Total Execution Time wordt berekend als de totale kruisvalidatietijd plus de training van het uiteindelijke model op de volledige trainingsset en de voorspelling op de testset.",
            "Cross-validation execution time is the wall-clock duration of the complete cross-validation call. Mean fit and score times are averages reported per fold. Final fit time measures fitting on the complete training partition; prediction time measures inference on the test partition.":
            "De uitvoeringstijd van de kruisvalidatie is de totale verstreken tijd van de volledige kruisvalidatieaanroep. De gemiddelde trainingstijd en scoretijd zijn gemiddelden die per fold worden gerapporteerd. De uiteindelijke trainingstijd meet hoe lang het trainen op de volledige trainingsverzameling duurt; de voorspeltijd meet hoe lang voorspellen op de testverzameling duurt.",
            "These are run-specific measurements. They depend on hardware, parallelism, software versions, system load, data size and estimator configuration. Cross-validation execution time is the elapsed wall-clock time for the complete cross_validate call. Mean fit time and mean score time are averages of per-fold measurements returned by scikit-learn. With parallel jobs, fold work may overlap, so the sum of the mean fold timings does not represent the wall-clock duration.":
            "Dit zijn metingen die specifiek zijn voor deze uitvoering. Ze hangen af van de hardware, parallelle verwerking, softwareversies, systeembelasting, omvang van de gegevens en configuratie van het model. De kruisvalidatieduur is de totale verstreken tijd van de volledige aanroep van <code>cross_validate</code>. De gemiddelde trainingstijd en scoretijd zijn gemiddelden van de metingen per fold die scikit-learn teruggeeft. Bij parallelle taken kunnen folds gelijktijdig worden verwerkt. De som van de gemiddelde foldtijden komt dan niet overeen met de totale verstreken tijd.",
            "Final fit time is measured separately after cross-validation, when a fresh cloned estimator is fitted on all training observations. Prediction time is measured for predictions on the held-out test partition. These timings do not include every activity in the complete application, such as initial data loading, report generation, plotting or writing all CSV files. They should be used to compare models within this run rather than as guaranteed production response times.":
            "De uiteindelijke trainingstijd wordt afzonderlijk na de kruisvalidatie gemeten. Daarbij wordt een nieuw gekloond model getraind op alle trainingsobservaties. De voorspeltijd wordt gemeten voor voorspellingen op de afzonderlijke testverzameling. Deze tijden omvatten niet alle activiteiten van de volledige toepassing, zoals het aanvankelijk laden van gegevens, het genereren van het rapport, het maken van grafieken of het schrijven van alle CSV-bestanden. Gebruik ze om modellen binnen deze uitvoering te vergelijken, niet als gegarandeerde responstijden voor een productieomgeving.",
            "No execution-time data found. Run the updated evaluation module to populate this table.":
            "Geen gegevens over uitvoeringstijden gevonden. Voer de bijgewerkte evaluatiemodule uit om deze tabel te vullen.",
            "No results available.": "Geen resultaten beschikbaar.",
            "Test-set metrics and cross-validation metrics.": "Maatstaven op de testset en maatstaven uit de kruisvalidatie.",
            "Predictions from all models on the same held-out test set.": "Voorspellingen van alle modellen op dezelfde afzonderlijke testset.",
            "MAE and RMSE are computed against the same held-out observations. Classification predictions are integer quality labels; regression predictions remain continuous.":
            "MAE en RMSE worden berekend op basis van dezelfde afzonderlijke testobservaties. Classificatievoorspellingen zijn gehele kwaliteitslabels; regressievoorspellingen blijven continu.",
            "Load the data.": "Gegevens laden.",
            "Prepare the data.": "Gegevens voorbereiden.",
            "Create the hold-out split.": "De afzonderlijke train-/testverdeling maken.",
            "Evaluate candidate models.": "De kandidaatmodellen evalueren.",
            "Save and visualize results.": "Resultaten opslaan en visualiseren.",
            "Accuracy:": "Nauwkeurigheid:", "Precision:": "Precisie:",
            "Recall:": "Recall:", "Weighted F1:": "Gewogen F1:",
            "Macro F1:": "Macro-F1:", "Confusion matrix:": "Confusiematrix:",
            "Classification comparison:": "Classificatievergelijking:",
            "Regression comparison:": "Regressievergelijking:",
            "Actual versus predicted:": "Werkelijk versus voorspeld:",
            "Confusion matrices:": "Confusiematrices:",
            "Feature importance:": "Kenmerkbelangrijkheid:",
            "The fraction of test observations for which the predicted class exactly matches the actual class.":
            "Het aandeel testobservaties waarvoor de voorspelde klasse exact overeenkomt met de werkelijke klasse.",
            "Among observations assigned to a class, how often that assignment is correct. Weighted precision averages class precision values using each class's support.":
            "Van de observaties die aan een klasse zijn toegewezen: hoe vaak is die toewijzing correct? Gewogen precisie berekent het gemiddelde van de precisie per klasse, waarbij het aantal observaties per klasse als gewicht wordt gebruikt.",
            "Among observations that truly belong to a class, how many are identified. Weighted recall uses class support as its weights.":
            "Van de observaties die werkelijk tot een klasse behoren: hoeveel daarvan worden herkend? Bij gewogen recall wordt het aantal observaties per klasse als gewicht gebruikt.",
            "The support-weighted average of class-level F1 scores. F1 combines precision and recall using their harmonic mean.":
            "Het gemiddelde van de F1-scores per klasse, gewogen naar het aantal observaties per klasse. F1 combineert precisie en recall met behulp van hun harmonisch gemiddelde.",
            "The unweighted average of the F1 scores for the individual classes. Each class contributes equally, regardless of how many observations it contains.":
            "Het ongewogen gemiddelde van de F1-scores van de afzonderlijke klassen. Iedere klasse telt even zwaar mee, ongeacht het aantal observaties in die klasse.",
            "A count table comparing actual and predicted classes. Rows represent actual labels and columns represent predicted labels. The diagonal contains correct predictions; off-diagonal cells show which classes were confused.":
            "Een telmatrix die werkelijke en voorspelde klassen vergelijkt. De rijen vertegenwoordigen de werkelijke labels en de kolommen de voorspelde labels. De diagonaal bevat correcte voorspellingen; cellen buiten de diagonaal tonen welke klassen met elkaar zijn verward.",
            "The average absolute difference between predicted and actual quality scores. It is expressed in quality-score points and is relatively easy to interpret.":
            "Het gemiddelde absolute verschil tussen voorspelde en werkelijke kwaliteitsscores. Het wordt uitgedrukt in kwaliteitspunten en is relatief eenvoudig te interpreteren.",
            "The square root of the average squared prediction error. Larger errors have a stronger influence on RMSE than on MAE.":
            "De wortel uit de gemiddelde gekwadrateerde voorspellingsfout. Grote fouten hebben bij RMSE meer invloed dan bij MAE.",
            "Indicates how well the predictions account for variation in the target compared with a constant-mean baseline. A value closer to 1 indicates a better fit; a negative test-set value means the model performs worse on that test set than the mean-prediction baseline.":
            "Geeft aan hoe goed de voorspellingen de variatie in de doelvariabele verklaren ten opzichte van een basisvoorspelling die altijd het gemiddelde gebruikt. Een waarde dichter bij 1 duidt op een betere overeenkomst. Een negatieve waarde op de testset betekent dat het model slechter presteert dan de basisvoorspelling met het gemiddelde.",
            "This is an educational model-comparison experiment, not a validated production wine-grading system.":
            "Dit is een educatief experiment om modellen te vergelijken en geen gevalideerd productiesysteem voor het beoordelen van wijn.",
            "The results depend on the dataset, selected features, train/test split, random seed, estimator settings and software environment.":
            "De resultaten zijn afhankelijk van de dataset, geselecteerde kenmerken, train-/testverdeling, toevalsseed, modelinstellingen en softwareomgeving.",
            "The test partition is a single hold-out sample. Different splits or external data may produce different results.":
            "De testverzameling is één afzonderlijke steekproef. Andere gegevensverdelingen of externe gegevens kunnen tot andere resultaten leiden.",
            "Quality is ordinal, while the regression formulation treats it as a numeric target. MAE and RMSE are informative but do not capture every aspect of ordinal classification.":
            "Kwaliteit is ordinaal, terwijl de regressieformulering kwaliteit als een numerieke doelvariabele behandelt. MAE en RMSE zijn informatief, maar beschrijven niet ieder aspect van classificatie met geordende klassen.",
            "The project evaluates the configured estimators; it does not perform hyperparameter optimization as part of this workflow.":
            "Het project evalueert de geconfigureerde modellen; hyperparameteroptimalisatie maakt geen deel uit van deze werkwijze.",
            "Feature importance is not a causal explanation. Further analysis, such as permutation importance or SHAP, would be needed for additional forms of model explanation.":
            "Kenmerkbelangrijkheid is geen causale verklaring. Voor aanvullende vormen van modeluitleg is verdere analyse nodig, bijvoorbeeld met permutation importance of SHAP.",
        }
        extra_passages.update({
            "Each classifier predicts one discrete quality label. Accuracy is the fraction of exact matches. Precision asks how many predictions assigned to a class were correct; recall asks how many actual members of a class were found. Weighted averages weight each class by its number of test observations, while macro F1 gives every class equal weight.":
            "Iedere classifier voorspelt één afzonderlijk kwaliteitslabel. Nauwkeurigheid is het aandeel voorspellingen dat exact overeenkomt met het werkelijke label. Precisie geeft aan hoeveel voorspellingen voor een bepaalde klasse correct waren; recall geeft aan hoeveel werkelijke observaties van die klasse zijn herkend. Bij gewogen gemiddelden telt iedere klasse mee naar verhouding van het aantal testobservaties. Bij macro-F1 telt iedere klasse even zwaar mee.",
            "Here TP, FP and FN mean true positives, false positives and false negatives for a particular class; n<sub>k</sub> is the support of class k, N is the total number of observations and K is the number of classes. Higher values are generally better. A large gap between weighted and macro F1 can indicate that performance differs between frequent and infrequent classes. Cross-validation means and standard deviations describe performance variation across the five training folds.":
            "Hier staan TP, FP en FN voor respectievelijk true positives, false positives en false negatives voor een bepaalde klasse. n<sub>k</sub> is het aantal observaties van klasse k, N is het totale aantal observaties en K is het aantal klassen. Hogere waarden zijn over het algemeen beter. Een groot verschil tussen gewogen F1 en macro-F1 kan erop wijzen dat de prestaties verschillen tussen veelvoorkomende en zeldzame klassen. De gemiddelden en standaarddeviaties van de kruisvalidatie beschrijven de variatie in prestaties over de vijf trainingsfolds.",
            "A regressor predicts a continuous quality score. MAE is the average absolute distance between prediction and actual score. RMSE also measures error in quality-score points, but penalizes large errors more strongly. R² compares the model with a baseline that always predicts the mean target value.":
            "Een regressiemodel voorspelt een continue kwaliteitsscore. MAE is de gemiddelde absolute afstand tussen de voorspelling en de werkelijke score. RMSE meet de fout eveneens in kwaliteitspunten, maar bestraft grote fouten sterker. R² vergelijkt het model met een basisvoorspelling die altijd het gemiddelde van de doelvariabele voorspelt.",
            "In these formulas, y is the actual score, ŷ is the prediction, ȳ is the mean actual score and N is the number of observations. Lower MAE and RMSE are better; higher R² is better. MAE gives every absolute prediction error a linear contribution. If one prediction is wrong by four quality points, its contribution to the absolute-error sum is four. RMSE squares each error before averaging, so a four-point error contributes sixteen to the squared-error sum before the square root is applied. This makes RMSE more sensitive to occasional large mistakes.":
            "In deze formules is y de werkelijke score, ŷ de voorspelling, ȳ het gemiddelde van de werkelijke scores en N het aantal observaties. Lagere MAE- en RMSE-waarden zijn beter; een hogere R² is beter. Bij MAE telt iedere absolute voorspellingsfout lineair mee. Als één voorspelling vier kwaliteitspunten afwijkt, is de bijdrage aan de som van absolute fouten vier. Bij RMSE wordt iedere fout eerst gekwadrateerd en daarna gemiddeld. Een fout van vier punten draagt daardoor zestien bij aan de som van gekwadrateerde fouten, voordat de wortel wordt genomen. Hierdoor is RMSE gevoeliger voor incidentele grote fouten.",
            "MAE can be read directly in quality-score points. For example, an MAE of 0.5 means that the average absolute difference between predicted and actual scores is half a quality point on this test set. It does not mean that every prediction is within half a point: some errors may be larger and others smaller. RMSE is also expressed in quality-score points after taking the square root.":
            "MAE kan rechtstreeks worden gelezen in kwaliteitspunten. Een MAE van 0,5 betekent bijvoorbeeld dat het gemiddelde absolute verschil tussen voorspelde en werkelijke scores op deze testset een half kwaliteitspunt bedraagt. Dit betekent niet dat iedere voorspelling minder dan een half punt afwijkt: sommige fouten kunnen groter zijn en andere kleiner. Ook RMSE wordt na het nemen van de wortel uitgedrukt in kwaliteitspunten.",
            "R² compares the model's squared errors with the squared errors from using the mean actual target as a constant prediction. An R² of 1 represents perfect predictions. An R² of 0 means the model is no better than that mean baseline in squared-error terms on the evaluated data. A negative R² means it is worse than the baseline. R² is not the percentage of predictions that are correct, and it can be negative on held-out data.":
            "R² vergelijkt de gekwadrateerde fouten van het model met de fouten die ontstaan wanneer steeds het gemiddelde van de werkelijke doelwaarden wordt voorspeld. Een R² van 1 staat voor perfecte voorspellingen. Een R² van 0 betekent dat het model op de beoordeelde gegevens niet beter presteert dan deze gemiddelde basisvoorspelling, gemeten met gekwadrateerde fouten. Een negatieve R² betekent dat het model slechter presteert dan de basisvoorspelling. R² is niet het percentage correcte voorspellingen en kan op afzonderlijke testgegevens negatief zijn.",
            "Regression predictions are not rounded before these metrics are computed. A predicted value such as 6.4 is compared directly with an actual integer score such as 7, giving an absolute error of 0.6. Rounding would change the evaluation question and could hide useful information in the continuous prediction.":
            "Regressievoorspellingen worden niet afgerond voordat deze maatstaven worden berekend. Een voorspelde waarde zoals 6,4 wordt rechtstreeks vergeleken met een werkelijke gehele score zoals 7. De absolute fout is dan 0,6. Afronden zou de evaluatievraag veranderen en kan nuttige informatie uit de continue voorspelling verbergen.",
            "Cross-validation MAE and RMSE are reported as positive error values. The underlying scikit-learn scorers return negative values because its model-selection convention treats larger scores as better; the evaluation code reverses the sign when displaying the mean. The reported standard deviations are unchanged by this sign reversal.":
            "MAE en RMSE uit de kruisvalidatie worden als positieve foutwaarden weergegeven. De onderliggende scorers van scikit-learn geven negatieve waarden terug, omdat de modelselectieconventie hogere scores als beter beschouwt. De evaluatiecode keert het teken om bij het weergeven van het gemiddelde. De gerapporteerde standaarddeviaties veranderen niet door deze tekenomkering.",
            "Both task types are scored against the same held-out observations. Classifier outputs are integer labels; regression outputs remain continuous. This makes the numerical error comparison consistent in terms of the observations, but the predictions still have different semantics.":
            "Beide taaktypen worden beoordeeld op dezelfde afzonderlijke testobservaties. Classificatiemodellen geven gehele labels als uitvoer; regressiemodellen behouden continue waarden. Daardoor is de numerieke vergelijking van fouten gebaseerd op dezelfde observaties, maar hebben de voorspellingen nog steeds een verschillende betekenis.",
            "For a classifier, the predicted class is used directly as an integer quality score. For a regressor, a value such as 6.4 is compared directly with the actual score; it is not rounded to 6. Consider this table together with weighted/macro F1 and the confusion matrices. MAE and RMSE do not capture every aspect of an ordinal classification problem.":
            "Bij een classifier wordt de voorspelde klasse rechtstreeks gebruikt als gehele kwaliteitsscore. Bij een regressiemodel wordt een waarde zoals 6,4 rechtstreeks met de werkelijke score vergeleken; deze wordt niet afgerond naar 6. Bekijk deze tabel samen met gewogen F1, macro-F1 en de confusiematrices. MAE en RMSE beschrijven niet ieder aspect van een classificatieprobleem met geordende klassen.",
            "For example, suppose the actual quality is 7. A classifier predicting 6 has an absolute error of 1, while a classifier predicting 3 has an absolute error of 4. Accuracy counts both as incorrect, but MAE and RMSE distinguish their distance from the true score. This is one reason the combined comparison is useful for an ordered target.":
            "Stel bijvoorbeeld dat de werkelijke kwaliteit 7 is. Een classifier die 6 voorspelt, heeft een absolute fout van 1; een classifier die 3 voorspelt, heeft een absolute fout van 4. Nauwkeurigheid beschouwt beide voorspellingen als onjuist, maar MAE en RMSE maken onderscheid tussen de afstanden tot de werkelijke score. Dit is een van de redenen waarom de gecombineerde vergelijking nuttig is bij een geordende doelvariabele.",
            "There are still important differences. Classification is trained to choose a category, not necessarily to minimize numerical distance between scores. Regression is trained to estimate a numeric target and may return values between the available labels. A lower MAE does not automatically mean a model has better class-wise precision or recall. The best interpretation therefore uses the combined error table as one view, alongside the classification-specific metrics and confusion matrices.":
            "Er blijven belangrijke verschillen bestaan. Een classificatiemodel wordt getraind om een categorie te kiezen en niet noodzakelijk om de numerieke afstand tussen scores te minimaliseren. Een regressiemodel wordt getraind om een numerieke doelwaarde te schatten en kan waarden tussen de beschikbare labels teruggeven. Een lagere MAE betekent niet automatisch dat een model een betere precisie of recall per klasse heeft. De beste interpretatie gebruikt de gecombineerde foutentabel daarom als één perspectief, naast de specifieke classificatiemaatstaven en confusiematrices.",
            "Overall averages can hide weak performance on particular quality labels. This table reports precision, recall, F1 and support for each class and classifier. Support is the number of actual test observations in that class. Compare the class-level F1 scores and recall values to identify labels that are difficult for a model to recognize.":
            "Algemene gemiddelden kunnen zwakke prestaties op bepaalde kwaliteitslabels verhullen. Deze tabel toont precisie, recall, F1 en support voor iedere klasse en classifier. Support is het aantal werkelijke testobservaties in die klasse. Vergelijk de F1-scores en recall-waarden per klasse om te bepalen welke labels een model moeilijk herkent.",
            "A low recall means that many actual examples of that class were assigned to other labels. A low precision means that predictions of that class often came from other actual labels.":
            "Een lage recall betekent dat veel werkelijke voorbeelden van die klasse aan andere labels zijn toegewezen. Een lage precisie betekent dat voorspellingen van die klasse vaak afkomstig zijn van observaties die in werkelijkheid tot andere klassen behoren.",
            "Support is important when reading this table. A metric based on a small number of examples can change substantially when only a few observations are classified differently. A class with high support contributes more to weighted averages, but a rare class contributes equally to macro F1. Do not compare class F1 values without also checking support and the confusion matrix.":
            "Support is belangrijk bij het lezen van deze tabel. Een maatstaf die op weinig voorbeelden is gebaseerd, kan sterk veranderen wanneer slechts enkele observaties anders worden geclassificeerd. Een klasse met een hoge support draagt meer bij aan gewogen gemiddelden, maar een zeldzame klasse telt bij macro-F1 even zwaar mee. Vergelijk F1-waarden per klasse daarom altijd samen met support en de confusiematrix.",
            "Each row corresponds to one held-out test observation. The Actual column contains the true quality score; the other columns contain each model's prediction for that same observation. Classifier columns contain discrete labels, while regressor columns may contain decimal values. Large absolute differences indicate larger individual prediction errors.":
            "Iedere rij komt overeen met één observatie uit de afzonderlijke testset. De kolom Werkelijk bevat de echte kwaliteitsscore; de overige kolommen bevatten de voorspelling van ieder model voor dezelfde observatie. Kolommen van classifiers bevatten afzonderlijke labels, terwijl kolommen van regressiemodellen decimale waarden kunnen bevatten. Grote absolute verschillen wijzen op grotere individuele voorspellingsfouten.",
            "Use this table to inspect individual examples; use aggregate metrics above to summarize performance over the full test set. The row order is the order of the held-out test observations and does not imply a ranking or time sequence. A useful manual inspection is to identify observations where models disagree, then compare the size and direction of their errors. This can reveal whether a model tends to overpredict or underpredict quality, although the full set of rows should be considered before drawing a general conclusion.":
            "Gebruik deze tabel om afzonderlijke voorbeelden te bekijken; gebruik de samengevatte maatstaven hierboven om de prestaties over de volledige testset te beoordelen. De rijvolgorde is gelijk aan de volgorde van de afzonderlijke testobservaties en geeft geen rangschikking of tijdsvolgorde aan. Een nuttige handmatige controle is om observaties te zoeken waarbij modellen van elkaar verschillen en vervolgens de grootte en richting van hun fouten te vergelijken. Zo kan zichtbaar worden of een model bepaalde kwaliteitsscores meestal te hoog of te laag voorspelt. Bekijk wel de volledige verzameling rijen voordat je een algemene conclusie trekt.",
            "Rows represent actual quality labels; columns represent predictions.":
            "De rijen vertegenwoordigen de werkelijke kwaliteitslabels; de kolommen vertegenwoordigen de voorspellingen.",
            "Each cell counts observations with the row's actual class and the column's predicted class. Correct predictions lie on the main diagonal. Off-diagonal cells show the direction and frequency of class confusion. For example, a count in row 7 and column 6 represents wines whose actual quality was 7 but which the model predicted as 6.":
            "Iedere cel telt het aantal observaties met de werkelijke klasse uit de betreffende rij en de voorspelde klasse uit de betreffende kolom. Correcte voorspellingen staan op de hoofddiagonaal. Cellen buiten de diagonaal tonen in welke richting en hoe vaak klassen met elkaar worden verward. Een aantal in rij 7 en kolom 6 staat bijvoorbeeld voor wijnen met een werkelijke kwaliteit van 7 die door het model als 6 zijn voorspeld.",
            "C<sub>ij</sub> is the count in actual-class row i and predicted-class column j. Row totals are actual class support; column totals are the number of predictions assigned to each class. A row with many values outside the diagonal indicates that the model often fails to recognize that actual class. A column with many off-diagonal values indicates that the model frequently assigns other actual classes to that predicted label.":
            "C<sub>ij</sub> is het aantal observaties in rij i van de werkelijke klasse en kolom j van de voorspelde klasse. Rijt totalen geven de werkelijke aantallen per klasse weer; kolomtotalen tonen hoe vaak iedere klasse is voorspeld. Een rij met veel waarden buiten de diagonaal geeft aan dat het model de betreffende werkelijke klasse vaak niet herkent. Een kolom met veel waarden buiten de diagonaal betekent dat het model andere werkelijke klassen regelmatig aan dat voorspelde label toewijst.",
            "Because quality labels are ordered, it is useful to distinguish nearby confusions from distant confusions. Confusing quality 6 with 7 is different in magnitude from confusing 6 with 3. The matrix makes these patterns visible, while MAE and RMSE summarize the numerical distance. A confusion matrix contains counts, not percentages; compare row totals before concluding that one class has a higher error rate than another.":
            "Omdat kwaliteitslabels een vaste volgorde hebben, is het nuttig onderscheid te maken tussen verwarring met een nabijgelegen klasse en verwarring met een verafgelegen klasse. Een verwisseling van kwaliteit 6 met 7 verschilt qua omvang van een verwisseling van 6 met 3. De matrix maakt deze patronen zichtbaar, terwijl MAE en RMSE de numerieke afstand samenvatten. Een confusiematrix bevat aantallen en geen percentages. Vergelijk daarom de rijtotalen voordat je concludeert dat een klasse een hoger foutenpercentage heeft dan een andere klasse.",
        })
        passages.update(extra_passages)
        passages.update({
            "These are run-specific measurements. They depend on hardware, parallelism, software versions, system load, data size and estimator configuration. Cross-validation execution time is the elapsed wall-clock time for the complete cross_validate call. Mean fit time and mean score time are averages of per-fold measurements returned by scikit-learn. With parallel jobs, fold work may overlap, so the sum of the mean fold timings does not represent the wall-clock duration.":
            "Dit zijn metingen die specifiek zijn voor deze uitvoering. Ze hangen af van hardware, parallelisme, softwareversies, systeembelasting, gegevensomvang en modelinstellingen. De kruisvalidatieduur is de verstreken kloktijd van de volledige aanroep van cross_validate. De gemiddelde trainingstijd en scoretijd zijn gemiddelden van metingen per fold die scikit-learn teruggeeft. Bij parallelle uitvoering kunnen folds elkaar overlappen; de som van gemiddelde foldtijden is daarom niet gelijk aan de verstreken kloktijd.",
        })
        passages.update({
            "In these formulas, y is the actual score, ŷ is the prediction, ȳ is the mean actual score and N is the number of observations. Lower MAE and RMSE are better; higher R² is better. MAE gives every absolute prediction error a linear contribution. If one prediction is wrong by four target units, its contribution to the absolute-error sum is four. RMSE squares each error before averaging, so a four-point error contributes sixteen to the squared-error sum before the square root is applied. This makes RMSE more sensitive to occasional large mistakes.":
            "In deze formules is y de werkelijke doelwaarde, ŷ de voorspelling, ȳ het gemiddelde van de werkelijke doelwaarden en N het aantal observaties. Lagere MAE- en RMSE-waarden zijn beter; een hogere R² is beter. Bij MAE telt iedere absolute voorspellingsfout lineair mee. Een fout van vier doelwaarde-eenheden draagt vier bij aan de som van absolute fouten. Bij RMSE wordt iedere fout eerst gekwadrateerd en daarna gemiddeld. Een fout van vier eenheden draagt daardoor zestien bij aan de som van gekwadrateerde fouten, voordat de wortel wordt genomen. Hierdoor is RMSE gevoeliger voor incidentele grote fouten.",
            "MAE can be read directly in the units of the target variable. For example, an MAE of 0.5 means that the average absolute difference between predicted and actual values is half a target unit on this test set. It does not mean that every prediction is within half a point: some errors may be larger and others smaller. RMSE is also expressed in target units after taking the square root.":
            "MAE kan rechtstreeks worden gelezen in de eenheid van de doelvariabele. Een MAE van 0,5 betekent bijvoorbeeld dat het gemiddelde absolute verschil tussen voorspelde en werkelijke waarden op deze testset een halve doelwaarde-eenheid bedraagt. Dit betekent niet dat iedere voorspelling minder dan een halve eenheid afwijkt: sommige fouten kunnen groter zijn en andere kleiner. Ook RMSE wordt na het nemen van de wortel uitgedrukt in de eenheid van de doelvariabele.",
            "MAE and RMSE are computed against the same held-out observations. Classification predictions are discrete class labels; regression predictions remain continuous.":
            "MAE en RMSE worden berekend op dezelfde afzonderlijke testobservaties. Classificatiemodellen voorspellen afzonderlijke klassenlabels; regressiemodellen behouden continue voorspellingen.",
            "Cross-validation execution time is the wall-clock time for the complete cross_validate call. Mean fit time and mean score time are averages of per-fold measurements returned by scikit-learn. With parallel jobs, fold work may overlap, so the sum of the mean fold timings does not represent the wall-clock duration.":
            "De kruisvalidatieduur is de kloktijd van de volledige aanroep van cross_validate. De gemiddelde trainingstijd en scoretijd zijn gemiddelden van de metingen per fold die scikit-learn teruggeeft. Bij parallelle uitvoering kunnen folds elkaar overlappen. De som van gemiddelde foldtijden is daarom niet gelijk aan de verstreken kloktijd.",
            "These are run-specific measurements. They depend on hardware, parallelism, software versions, system load, data size and estimator configuration. Cross-validation execution time is the elapsed wall-clock time for the complete cross_validate call. Mean fit time and mean score time are averages of per-fold measurements returned by scikit-learn. With parallel jobs, fold work may overlap, so the sum of the mean fold timings does not represent the wall-clock duration.":
            "Dit zijn metingen die specifiek zijn voor deze uitvoering. Ze hangen af van hardware, parallelisme, softwareversies, systeembelasting, gegevensomvang en modelinstellingen. De kruisvalidatieduur is de verstreken kloktijd van de volledige aanroep van cross_validate. De gemiddelde trainingstijd en scoretijd zijn gemiddelden van metingen per fold die scikit-learn teruggeeft. Bij parallelle uitvoering kunnen folds elkaar overlappen; de som van gemiddelde foldtijden is daarom niet gelijk aan de verstreken kloktijd.",
            "Use this table to inspect individual examples; use aggregate metrics above to summarize performance over the full test set. The row order is the order of the held-out test observations and does not imply a ranking or time sequence. A useful manual inspection is to identify observations where models disagree, then compare the size and direction of their errors. This can reveal whether a model tends to overpredict or underpredict the target, although the full set of rows should be considered before drawing a general conclusion.":
            "Gebruik deze tabel om afzonderlijke voorbeelden te bekijken; gebruik de samengevatte maatstaven hierboven om de prestaties over de volledige testset te beoordelen. De rijvolgorde is gelijk aan de volgorde van de afzonderlijke testobservaties en geeft geen rangschikking of tijdsvolgorde aan. Een nuttige handmatige controle is om observaties te zoeken waarbij modellen van elkaar verschillen en vervolgens de grootte en richting van hun fouten te vergelijken. Zo kan zichtbaar worden of een model de doelwaarde meestal te hoog of te laag voorspelt. Bekijk de volledige verzameling rijen voordat je een algemene conclusie trekt.",
        })
        passages.update({
            "For a classifier, the predicted class label is used as the model's encoded class value. For a regressor, a continuous value is compared directly with the actual target; it is not rounded before the error is calculated. Consider this table together with weighted/macro F1 and the confusion matrices. MAE and RMSE do not capture every aspect of a classification problem.":
            "Bij een classifier wordt het voorspelde klassenlabel gebruikt als de gecodeerde klassewaarde van het model. Bij een regressiemodel wordt een continue waarde rechtstreeks vergeleken met de werkelijke doelwaarde; deze wordt niet afgerond voordat de fout wordt berekend. Bekijk deze tabel samen met gewogen/macro-F1 en de confusiematrices. MAE en RMSE beschrijven niet ieder aspect van een classificatieprobleem.",
            "For example, suppose the actual numeric target is 7. A prediction of 6 has an absolute error of 1, while a prediction of 3 has an absolute error of 4. Accuracy counts both class predictions as incorrect, but MAE and RMSE distinguish their numerical distance from the actual value. This comparison is meaningful when target labels have a numeric order.":
            "Stel bijvoorbeeld dat de werkelijke numerieke doelwaarde 7 is. Een voorspelling van 6 heeft een absolute fout van 1, terwijl een voorspelling van 3 een absolute fout van 4 heeft. Nauwkeurigheid beschouwt beide klassevoorspellingen als onjuist, maar MAE en RMSE maken onderscheid tussen de numerieke afstanden tot de werkelijke waarde. Deze vergelijking is betekenisvol wanneer doelklassen een numerieke volgorde hebben.",
            "Overall averages can hide weak performance on particular target classes. This table reports precision, recall, F1 and support for each class and classifier. Support is the number of actual test observations in that class. Compare the class-level F1 scores and recall values to identify labels that are difficult for a model to recognize.":
            "Algemene gemiddelden kunnen zwakke prestaties op bepaalde doelklassen verhullen. Deze tabel toont precisie, recall, F1 en support voor iedere klasse en classifier. Support is het aantal werkelijke testobservaties in die klasse. Vergelijk de F1-scores en recall-waarden per klasse om te bepalen welke labels een model moeilijk herkent.",
            "Each row corresponds to one held-out test observation. The Actual column contains the true target value; the other columns contain each model's prediction for that same observation. Classifier columns contain discrete labels, while regressor columns may contain decimal values. Large absolute differences indicate larger individual prediction errors.":
            "Iedere rij komt overeen met één observatie uit de afzonderlijke testset. De kolom Werkelijk bevat de werkelijke doelwaarde; de overige kolommen bevatten de voorspelling van ieder model voor dezelfde observatie. Kolommen van classifiers bevatten afzonderlijke labels, terwijl kolommen van regressiemodellen decimale waarden kunnen bevatten. Grote absolute verschillen wijzen op grotere individuele voorspellingsfouten.",
            "When class labels have a meaningful order, it is useful to distinguish nearby confusions from distant confusions. The matrix makes these patterns visible, while MAE and RMSE summarize numerical distance. A confusion matrix contains counts, not percentages; compare row totals before concluding that one class has a higher error rate than another.":
            "Wanneer klassenlabels een betekenisvolle volgorde hebben, is het nuttig onderscheid te maken tussen verwarring met een nabije klasse en verwarring met een ver verwijderde klasse. De matrix maakt deze patronen zichtbaar, terwijl MAE en RMSE de numerieke afstand samenvatten. Een confusiematrix bevat aantallen en geen percentages. Vergelijk daarom de rijtotalen voordat je concludeert dat een klasse een hoger foutenpercentage heeft dan een andere klasse.",
        })

        generic_passages = {
            "This experiment compares machine-learning models using a supervised dataset. The target variable is <code>{target}</code>; the remaining columns are input features. No assumptions are made here about the subject area or meaning of the target. The counts below describe the data actually prepared in this run.":
            "Dit experiment vergelijkt machine-learningmodellen op basis van een dataset voor begeleid leren. De doelvariabele is <code>{target}</code>; de overige kolommen zijn invoerkenmerken. Dit rapport doet geen aannames over het toepassingsgebied of de betekenis van de doelvariabele. De onderstaande aantallen beschrijven de gegevens die in deze uitvoering daadwerkelijk zijn voorbereid.",
            "Load the configured dataset and inspect its structure, data types and missing values.":
            "Laad de in de configuratie opgegeven dataset en inspecteer de structuur, gegevenstypen en ontbrekende waarden.",
            "Remove incomplete rows, separate the feature matrix <code>X</code> from target vector <code>y</code>, and prepare the target values for modelling.":
            "Verwijder onvolledige rijen, splits de kenmerkentabel <code>X</code> af van de doelvector <code>y</code> en bereid de doelwaarden voor op modellering.",
            "Split the observations into training and test partitions using the configured test fraction and random state. Classification uses stratification where applicable.":
            "Verdeel de observaties in een trainingsset en testset met het ingestelde testpercentage en de ingestelde random state. Bij classificatie wordt waar mogelijk gestratificeerd.",
            "Run cross-validation on the training data only: <code>StratifiedKFold</code> for classification and <code>KFold</code> for regression.":
            "Voer kruisvalidatie uitsluitend uit op de trainingsgegevens: <code>StratifiedKFold</code> voor classificatie en <code>KFold</code> voor regressie.",
            "Fit each estimator on the full training partition and evaluate it on the untouched test partition.":
            "Train ieder model op de volledige trainingsset en beoordeel het op de onaangeroerde testset.",
            "Save result tables, confusion matrices, visualizations and this report.":
            "Sla resultaatstabellen, confusiematrices, visualisaties en dit rapport op.",
            "Classification treats each target value as a separate category and predicts one of the known labels. Regression treats the target as a numeric quantity and predicts a continuous value. When the target is ordered, the distance between values can matter: predicting a nearby value may be a smaller error than predicting a distant value. MAE and RMSE capture numerical distance, while classification metrics show exact-label performance and class-specific behavior.":
            "Bij classificatie wordt iedere doelwaarde als een afzonderlijke categorie behandeld en voorspelt het model een van de bekende labels. Bij regressie wordt de doelvariabele als een numerieke grootheid behandeld en voorspelt het model een continue waarde. Wanneer de doelwaarden een volgorde hebben, kan de afstand ertussen van belang zijn: een voorspelling van een nabije waarde kan een kleinere fout zijn dan een voorspelling van een ver verwijderde waarde. MAE en RMSE meten de numerieke afstand; classificatiemaatstaven tonen de prestaties op exacte labels en per klasse.",
            "The held-out test partition is not used to select or fit models during cross-validation. In each cross-validation run, the training partition is divided into folds. Each fold is used once for validation while the other folds are used to fit the model. The mean summarizes performance across folds; the standard deviation describes variation between folds. This gives a view of stability in addition to the single held-out test score.":
            "De afzonderlijke testset wordt niet gebruikt om modellen te selecteren of te trainen tijdens de kruisvalidatie. Bij iedere kruisvalidatie wordt de trainingsset verdeeld in folds. Iedere fold wordt één keer als validatieset gebruikt; de overige folds worden gebruikt om het model te trainen. Het gemiddelde vat de prestaties over de folds samen; de standaarddeviatie beschrijft de variatie tussen folds. Dit geeft naast de afzonderlijke testscore inzicht in de stabiliteit.",
            "The input features are the columns supplied to the algorithms. Their meaning depends on the dataset and its documentation. A model learns statistical relationships between these input columns and the target values in the training data. Predictions are estimates based on learned patterns; they do not establish that an input feature causes a target value.":
            "De invoerkenmerken zijn de kolommen die aan de algoritmen worden aangeboden. Hun betekenis hangt af van de dataset en de bijbehorende documentatie. Een model leert statistische verbanden tussen deze invoerkolommen en de doelwaarden in de trainingsgegevens. Voorspellingen zijn schattingen op basis van aangeleerde patronen; ze tonen niet aan dat een invoerkenmerk een doelwaarde veroorzaakt.",
            "Each classifier predicts one discrete target label. Accuracy is the fraction of exact matches. Precision asks how many predictions assigned to a class were correct; recall asks how many actual members of a class were found. Weighted averages weight each class by its number of test observations, while macro F1 gives every class equal weight.":
            "Iedere classifier voorspelt één afzonderlijk doelklassenlabel. Nauwkeurigheid is het aandeel exacte overeenkomsten. Precisie geeft aan welk deel van de voorspellingen voor een klasse correct was; recall geeft aan welk deel van de werkelijke observaties van een klasse is gevonden. Bij gewogen gemiddelden telt iedere klasse mee naar verhouding van het aantal testobservaties; bij macro-F1 telt iedere klasse even zwaar.",
            "A regressor predicts a continuous target value. MAE is the average absolute distance between prediction and actual score. RMSE also measures error in target-value units, but penalizes large errors more strongly. R² compares the model with a baseline that always predicts the mean target value.":
            "Een regressiemodel voorspelt een continue doelwaarde. MAE is de gemiddelde absolute afstand tussen de voorspelling en de werkelijke waarde. RMSE meet de fout eveneens in de eenheid van de doelvariabele, maar bestraft grote fouten sterker. R² vergelijkt het model met een basisvoorspelling die altijd het gemiddelde van de doelvariabele voorspelt.",
            "Overall averages can hide weak performance on particular target classes. This table reports precision, recall, F1 and support for each class and classifier. Support is the number of actual test observations in that class. Compare the class-level F1 scores and recall values to identify labels that are difficult for a model to recognize.":
            "Algemene gemiddelden kunnen zwakke prestaties op bepaalde doelklassen verhullen. Deze tabel toont precisie, recall, F1 en support voor iedere klasse en classifier. Support is het aantal werkelijke testobservaties in die klasse. Vergelijk de F1-scores en recall-waarden per klasse om te bepalen welke labels een model moeilijk herkent.",
            "The Actual column contains the true target value; the other columns contain each model's prediction for that same observation. Classifier columns contain discrete labels, while regressor columns may contain decimal values. Large absolute differences indicate larger individual prediction errors.":
            "De kolom Werkelijk bevat de werkelijke doelwaarde; de overige kolommen bevatten de voorspelling van ieder model voor dezelfde observatie. Kolommen van classifiers bevatten afzonderlijke labels, terwijl kolommen van regressiemodellen decimale waarden kunnen bevatten. Grote absolute verschillen wijzen op grotere individuele voorspellingsfouten.",
            "When class labels have an order, it is useful to distinguish nearby confusions from distant confusions. The matrix makes these patterns visible, while MAE and RMSE summarize numerical distance. A confusion matrix contains counts, not percentages; compare row totals before concluding that one class has a higher error rate than another.":
            "Wanneer klassenlabels een volgorde hebben, is het nuttig onderscheid te maken tussen verwarring met een nabije klasse en verwarring met een ver verwijderde klasse. De matrix maakt deze patronen zichtbaar, terwijl MAE en RMSE de numerieke afstand samenvatten. Een confusiematrix bevat aantallen en geen percentages. Vergelijk daarom de rijtotalen voordat je concludeert dat een klasse een hoger foutenpercentage heeft dan een andere klasse.",
        }
        passages.update(generic_passages)


        # HTML source strings are often wrapped across several lines. Match
        # passage text independent of whitespace so no English paragraph is
        # accidentally left behind merely because of line wrapping.
        for english, dutch in passages.items():
            pattern = r"\s+".join(re.escape(part) for part in english.split())
            document = re.sub(pattern, lambda _match, value=dutch: value, document)

        # Translate remaining common phrases in headings, figure names and captions.
        for english, dutch in sorted(translations.items(), key=lambda item: len(item[0]), reverse=True):
            document = document.replace(english, dutch)

        # Translate remaining report-shell labels and timing formula fragments.
        document = document.replace(
            "Supervised classification and regression model evaluation.",
            "Evaluatie van machine-learningmodellen voor classificatie en regressie."
        )
        document = document.replace("Klasseificatie", "Classificatie")
        document = document.replace("Total Execution Time", "Totale uitvoeringstijd")
        document = document.replace("CV Mean Fit Time", "Gemiddelde trainingstijd per fold")
        document = document.replace("CV Mean Score Time", "Gemiddelde scoretijd per fold")
        document = document.replace("MAE<sub>classification</sub>", "MAE<sub>classificatie</sub>")
        document = document.replace("MAE<sub>regression</sub>", "MAE<sub>regressie</sub>")
        document = document.replace("RMSE<sub>classification</sub>", "RMSE<sub>classificatie</sub>")
        document = document.replace("RMSE<sub>regression</sub>", "RMSE<sub>regressie</sub>")
        document = document.replace("CV Execution Time", "Kruisvalidatieduur")
        document = document.replace("Fit Execution Time", "Trainingstijd")
        document = document.replace("Predict Execution Time", "Voorspeltijd")
        document = document.replace(
            "Kruisvalidatieduur + Trainingstijd + Voorspeltijd",
            "Kruisvalidatieduur + Trainingstijd + Voorspeltijd"
        )
        document = re.sub(
            r"<p>These are run-specific measurements\..*?</p>",
            """<p>Dit zijn metingen die specifiek zijn voor deze uitvoering. Ze hangen af
van hardware, parallelisme, softwareversies, systeembelasting, gegevensomvang
en modelinstellingen. De kruisvalidatieduur is de verstreken kloktijd van de
volledige aanroep van <code>cross_validate</code>. De gemiddelde trainingstijd
en scoretijd zijn gemiddelden van metingen per fold die scikit-learn teruggeeft.
Bij parallelle uitvoering kunnen folds elkaar overlappen; de som van gemiddelde
foldtijden is daarom niet gelijk aan de verstreken kloktijd.</p>""",
            document, count=1, flags=re.DOTALL
        )
        document = document.replace("No results available.", "Geen resultaten beschikbaar.")
        document = document.replace("Figures and Visualizations", "Grafieken en visualisaties")

        # Keep relative image paths: both reports and the English PNG files
        # are stored in the same results directory.

        self.report_path.write_text(document, encoding="utf-8")
        print(f"Nederlandstalig HTML-rapport gegenereerd: {self.report_path}")
        return self.report_path



        generic_passages = {
            "This experiment compares machine-learning models using a supervised dataset. The target variable is <code>{target}</code>; the remaining columns are input features. No assumptions are made here about the subject area or meaning of the target. The counts below describe the data actually prepared in this run.":
            "Dit experiment vergelijkt machine-learningmodellen op basis van een dataset voor begeleid leren. De doelvariabele is <code>{target}</code>; de overige kolommen zijn invoerkenmerken. Dit rapport doet geen aannames over het toepassingsgebied of de betekenis van de doelvariabele. De onderstaande aantallen beschrijven de gegevens die in deze uitvoering daadwerkelijk zijn voorbereid.",
            "Load the configured dataset and inspect its structure, data types and missing values.":
            "Laad de in de configuratie opgegeven dataset en inspecteer de structuur, gegevenstypen en ontbrekende waarden.",
            "Remove incomplete rows, separate the feature matrix <code>X</code> from target vector <code>y</code>, and prepare the target values for modelling.":
            "Verwijder onvolledige rijen, splits de kenmerkentabel <code>X</code> af van de doelvector <code>y</code> en bereid de doelwaarden voor op modellering.",
            "Split the observations into training and test partitions using the configured test fraction and random state. Classification uses stratification where applicable.":
            "Verdeel de observaties in een trainingsset en testset met het ingestelde testpercentage en de ingestelde random state. Bij classificatie wordt waar mogelijk gestratificeerd.",
            "Run cross-validation on the training data only: <code>StratifiedKFold</code> for classification and <code>KFold</code> for regression.":
            "Voer kruisvalidatie uitsluitend uit op de trainingsgegevens: <code>StratifiedKFold</code> voor classificatie en <code>KFold</code> voor regressie.",
            "Fit each estimator on the full training partition and evaluate it on the untouched test partition.":
            "Train ieder model op de volledige trainingsset en beoordeel het op de onaangeroerde testset.",
            "Save result tables, confusion matrices, visualizations and this report.":
            "Sla resultaatstabellen, confusiematrices, visualisaties en dit rapport op.",
            "Classification treats each target value as a separate category and predicts one of the known labels. Regression treats the target as a numeric quantity and predicts a continuous value. When the target is ordered, the distance between values can matter: predicting a nearby value may be a smaller error than predicting a distant value. MAE and RMSE capture numerical distance, while classification metrics show exact-label performance and class-specific behavior.":
            "Bij classificatie wordt iedere doelwaarde als een afzonderlijke categorie behandeld en voorspelt het model een van de bekende labels. Bij regressie wordt de doelvariabele als een numerieke grootheid behandeld en voorspelt het model een continue waarde. Wanneer de doelwaarden een volgorde hebben, kan de afstand ertussen van belang zijn: een voorspelling van een nabije waarde kan een kleinere fout zijn dan een voorspelling van een ver verwijderde waarde. MAE en RMSE meten de numerieke afstand; classificatiemaatstaven tonen de prestaties op exacte labels en per klasse.",
            "The held-out test partition is not used to select or fit models during cross-validation. In each cross-validation run, the training partition is divided into folds. Each fold is used once for validation while the other folds are used to fit the model. The mean summarizes performance across folds; the standard deviation describes variation between folds. This gives a view of stability in addition to the single held-out test score.":
            "De afzonderlijke testset wordt niet gebruikt om modellen te selecteren of te trainen tijdens de kruisvalidatie. Bij iedere kruisvalidatie wordt de trainingsset verdeeld in folds. Iedere fold wordt één keer als validatieset gebruikt; de overige folds worden gebruikt om het model te trainen. Het gemiddelde vat de prestaties over de folds samen; de standaarddeviatie beschrijft de variatie tussen folds. Dit geeft naast de afzonderlijke testscore inzicht in de stabiliteit.",
            "The input features are the columns supplied to the algorithms. Their meaning depends on the dataset and its documentation. A model learns statistical relationships between these input columns and the target values in the training data. Predictions are estimates based on learned patterns; they do not establish that an input feature causes a target value.":
            "De invoerkenmerken zijn de kolommen die aan de algoritmen worden aangeboden. Hun betekenis hangt af van de dataset en de bijbehorende documentatie. Een model leert statistische verbanden tussen deze invoerkolommen en de doelwaarden in de trainingsgegevens. Voorspellingen zijn schattingen op basis van aangeleerde patronen; ze tonen niet aan dat een invoerkenmerk een doelwaarde veroorzaakt.",
            "Each classifier predicts one discrete target label. Accuracy is the fraction of exact matches. Precision asks how many predictions assigned to a class were correct; recall asks how many actual members of a class were found. Weighted averages weight each class by its number of test observations, while macro F1 gives every class equal weight.":
            "Iedere classifier voorspelt één afzonderlijk doelklassenlabel. Nauwkeurigheid is het aandeel exacte overeenkomsten. Precisie geeft aan welk deel van de voorspellingen voor een klasse correct was; recall geeft aan welk deel van de werkelijke observaties van een klasse is gevonden. Bij gewogen gemiddelden telt iedere klasse mee naar verhouding van het aantal testobservaties; bij macro-F1 telt iedere klasse even zwaar.",
            "A regressor predicts a continuous target value. MAE is the average absolute distance between prediction and actual score. RMSE also measures error in target-value units, but penalizes large errors more strongly. R² compares the model with a baseline that always predicts the mean target value.":
            "Een regressiemodel voorspelt een continue doelwaarde. MAE is de gemiddelde absolute afstand tussen de voorspelling en de werkelijke waarde. RMSE meet de fout eveneens in de eenheid van de doelvariabele, maar bestraft grote fouten sterker. R² vergelijkt het model met een basisvoorspelling die altijd het gemiddelde van de doelvariabele voorspelt.",
            "Overall averages can hide weak performance on particular target classes. This table reports precision, recall, F1 and support for each class and classifier. Support is the number of actual test observations in that class. Compare the class-level F1 scores and recall values to identify labels that are difficult for a model to recognize.":
            "Algemene gemiddelden kunnen zwakke prestaties op bepaalde doelklassen verhullen. Deze tabel toont precisie, recall, F1 en support voor iedere klasse en classifier. Support is het aantal werkelijke testobservaties in die klasse. Vergelijk de F1-scores en recall-waarden per klasse om te bepalen welke labels een model moeilijk herkent.",
            "The Actual column contains the true target value; the other columns contain each model's prediction for that same observation. Classifier columns contain discrete labels, while regressor columns may contain decimal values. Large absolute differences indicate larger individual prediction errors.":
            "De kolom Werkelijk bevat de werkelijke doelwaarde; de overige kolommen bevatten de voorspelling van ieder model voor dezelfde observatie. Kolommen van classifiers bevatten afzonderlijke labels, terwijl kolommen van regressiemodellen decimale waarden kunnen bevatten. Grote absolute verschillen wijzen op grotere individuele voorspellingsfouten.",
            "When class labels have an order, it is useful to distinguish nearby confusions from distant confusions. The matrix makes these patterns visible, while MAE and RMSE summarize numerical distance. A confusion matrix contains counts, not percentages; compare row totals before concluding that one class has a higher error rate than another.":
            "Wanneer klassenlabels een volgorde hebben, is het nuttig onderscheid te maken tussen verwarring met een nabije klasse en verwarring met een ver verwijderde klasse. De matrix maakt deze patronen zichtbaar, terwijl MAE en RMSE de numerieke afstand samenvatten. Een confusiematrix bevat aantallen en geen percentages. Vergelijk daarom de rijtotalen voordat je concludeert dat een klasse een hoger foutenpercentage heeft dan een andere klasse.",
        }
        passages.update(generic_passages)
    def _replace_confusion_matrix_section(self, document, evaluation, dataset):
        """Render readable, responsive Dutch confusion-matrix tables."""
        parts = [
            '<section id="confusion-matrices">',
            '<h2>Confusiematrices</h2>',
            """<p>Iedere matrix is berekend op dezelfde afzonderlijke testverzameling.
De rijen tonen de werkelijke klassen; de kolommen tonen de voorspelde klassen.
De waarden zijn aantallen observaties, geen percentages.</p>
<h3>Een confusiematrix lezen</h3>
<p>De diagonaal bevat de correcte voorspellingen. De overige cellen tonen
welke klassen met elkaar worden verward. De laatste rij en kolom tonen de totalen.</p>""",
        ]
        labels = list(getattr(dataset, "class_labels",
                              getattr(dataset, "quality_labels", [])))
        if not evaluation.confusion_matrices:
            parts.append('<p>Er zijn geen confusiematrices beschikbaar.</p>')
        else:
            for model_name, raw_matrix in evaluation.confusion_matrices.items():
                frame = pd.DataFrame(raw_matrix)
                if frame.shape[0] != frame.shape[1]:
                    parts.append(f'<h3>{html.escape(str(model_name))}</h3><p>Ongeldige matrix: het aantal rijen en kolommen verschilt.</p>')
                    continue
                if len(labels) != frame.shape[0]:
                    matrix_labels = list(range(frame.shape[0]))
                else:
                    matrix_labels = labels
                frame.index = [str(x) for x in matrix_labels]
                frame.columns = [str(x) for x in matrix_labels]
                frame.index.name = 'Werkelijke klasse ↓ / Voorspelde klasse →'
                frame['Rijtotaal'] = frame.sum(axis=1)
                totals = frame.drop(columns=['Rijtotaal']).sum(axis=0)
                totals['Rijtotaal'] = frame['Rijtotaal'].sum()
                frame.loc['Kolomtotaal'] = totals
                parts.append(f'<h3>{html.escape(str(model_name))}</h3>')
                parts.append('<div class="confusion-matrix-scroll" role="region" tabindex="0" aria-label="Confusiematrix">')
                parts.append(frame.to_html(
                    border=0, classes='results-table confusion-matrix',
                    escape=True, na_rep='0'
                ))
                parts.append('</div>')
                parts.append('<p class="table-explanation">De hoofddiagonaal bevat correcte voorspellingen. Cellen buiten de diagonaal bevatten classificatiefouten. Gebruik de schuifbalk onder de tabel als niet alle kolommen tegelijk zichtbaar zijn.</p>')
        parts.append('</section>')
        replacement = '\n'.join(parts)
        pattern = r'<section id="confusion-matrices">.*?</section>'
        updated, count = re.subn(pattern, lambda _match: replacement,
                                 document, count=1, flags=re.DOTALL)
        if count == 0:
            updated = updated.replace('</main>', replacement + '\n</main>', 1)
        css = """
.confusion-matrix-scroll { width:100%; max-width:100%; overflow-x:auto; margin:14px 0; border:1px solid #d5dce5; border-radius:7px; -webkit-overflow-scrolling:touch; }
.results-table.confusion-matrix { width:max-content; min-width:100%; border-collapse:collapse; margin:0; font-variant-numeric:tabular-nums; }
.results-table.confusion-matrix th, .results-table.confusion-matrix td { min-width:52px; padding:9px 12px; text-align:center; white-space:nowrap; border:1px solid #dce2e9; }
.results-table.confusion-matrix thead th { background:#294d70; color:#fff; }
.results-table.confusion-matrix tbody th { background:#e9eef4; text-align:left; }
.results-table.confusion-matrix tbody tr td:first-of-type { background:#d9eee2; font-weight:700; }
.results-table.confusion-matrix tbody tr:last-child th, .results-table.confusion-matrix tbody tr:last-child td { background:#edf1f5; font-weight:700; }
"""
        if '</style>' in updated:
            updated = updated.replace('</style>', css + '\n</style>', 1)
        return updated

    def _add_report_introduction(self, sections, navigation, dataset):
        """Add a generic Dutch overview for any supervised dataset."""
        anchor = "experiment-overview"
        navigation.append(self._link("Overzicht van het experiment", anchor))
        target = html.escape(str(getattr(dataset, "target_column", "doelvariabele")))
        labels = getattr(dataset, "class_labels", getattr(dataset, "quality_labels", []))
        sections.append(f"""
<section id="{anchor}">
<h2>Overzicht van het experiment</h2>
<p>Dit experiment vergelijkt machine-learningmodellen op basis van een dataset
voor begeleid leren. De doelvariabele is <code>{target}</code>; de overige
kolommen zijn invoerkenmerken. Dit rapport doet geen aannames over het
toepassingsgebied of de betekenis van de doelvariabele. De onderstaande
aantallen beschrijven de gegevens die in deze uitvoering zijn voorbereid.</p>
<div class="metric-explainer">
<strong>Dataset in deze uitvoering</strong>
<ul>
<li>Voorbewerkte observaties: {dataset.number_of_observations}</li>
<li>Invoerkenmerken: {dataset.number_of_features}</li>
<li>Afzonderlijke testobservaties: {len(dataset.y_test)}</li>
<li>Doelklassen: {", ".join(map(str, labels))}</li>
</ul>
</div>
<h3>Experimentele werkwijze</h3>
<ol>
<li>Laad de geconfigureerde dataset en inspecteer de structuur, gegevenstypen en ontbrekende waarden.</li>
<li>Verwijder onvolledige rijen en splits de kenmerkentabel <code>X</code> af van de doelvector <code>y</code>.</li>
<li>Verdeel de observaties in een trainingsset en testset met het ingestelde testpercentage en de ingestelde random state.</li>
<li>Voer kruisvalidatie uitsluitend uit op de trainingsgegevens: <code>StratifiedKFold</code> voor classificatie en <code>KFold</code> voor regressie.</li>
<li>Train ieder model op de volledige trainingsset en beoordeel het op de onaangeroerde testset.</li>
<li>Sla resultaatstabellen, confusiematrices, visualisaties en dit rapport op.</li>
</ol>
<h3>Waarom zowel classificatie als regressie gebruiken?</h3>
<p>Bij classificatie wordt iedere doelwaarde als een afzonderlijke categorie
behandeld. Het model voorspelt een van de bekende labels. Bij regressie wordt
de doelvariabele als een numerieke grootheid behandeld en voorspelt het model
een continue waarde. Wanneer doelwaarden geordend zijn, kan de afstand tussen
waarden van belang zijn. MAE en RMSE meten die numerieke afstand; classificatie-
maatstaven tonen de prestaties op exacte labels en per klasse.</p>
</section>
""")

    def _add_explanatory_sections(self, sections, navigation, dataset):
        """Add Dutch explanations matching the depth of the English report."""
        anchor = "how-to-read-this-report"
        navigation.append(self._link("Deze rapportage lezen", anchor))
        target = html.escape(str(getattr(dataset, "target_column", "doelvariabele")))
        sections.append(f"""
<section id="{anchor}">
<h2>Deze rapportage lezen</h2>
<p>Dit rapport vergelijkt machine-learningmethoden voor een supervised
voorspeltaak. Het bevat twee formuleringen: classificatie en regressie.
De resultaten zijn gebaseerd op dezelfde voorbereide dataset en dezelfde
afzonderlijke testobservaties. Daardoor kunnen numerieke voorspellingsfouten
onderling worden vergeleken.</p>

<h3>Wat het experiment doet</h3>
<ol>
<li><strong>Gegevens laden.</strong> Het project leest de dataset die in de
configuratie is opgegeven. De doelkolom is <code>{target}</code>; de overige
kolommen worden als invoerkenmerken gebruikt.</li>
<li><strong>Gegevens voorbereiden.</strong> Onvolledige rijen worden verwijderd.
De kenmerkentabel <code>X</code> wordt gescheiden van de doelvector
<code>y</code>. De doelwaarden worden voorbereid in de representatie die
de modellen nodig hebben.</li>
<li><strong>Train-/testverdeling maken.</strong> De observaties worden verdeeld
in een trainingsset en een testset volgens het ingestelde testpercentage en
de random state. Bij classificatie wordt waar mogelijk gestratificeerd,
zodat de klassenverhoudingen behouden blijven.</li>
<li><strong>Modellen evalueren.</strong> Elk model wordt met kruisvalidatie
op de trainingsset beoordeeld. Daarna wordt het op de volledige trainingsset
getraind en op de afzonderlijke testset geëvalueerd.</li>
<li><strong>Resultaten opslaan en visualiseren.</strong> Het project schrijft
resultaatstabellen, confusiematrices, grafieken en dit HTML-rapport.</li>
</ol>

<h3>Overzicht van de dataset</h3>
<p>De dataset bevat observaties, invoerkenmerken en een doelvariabele. De
rapportkop toont het aantal observaties en kenmerken na de voorbereidende
stappen, samen met het aantal testobservaties. Gebruik deze aantallen bij de
interpretatie van de huidige uitvoering. De doelkolom <code>{target}</code>
bevat de waarde die wordt voorspeld. Het rapport toont niet aan dat een
afzonderlijk kenmerk een bepaalde doelwaarde veroorzaakt; een voorspellend
verband is geen bewijs voor causaliteit.</p>

<h3>Classificatie en regressie: wat is het verschil?</h3>
<p><strong>Classificatie</strong> behandelt ieder doelklassenlabel als een
afzonderlijke categorie. Een classifier geeft een van de labels uit de
trainingsgegevens terug. Maatstaven zoals nauwkeurigheid, precisie, recall
en F1 beschrijven hoe goed voorspelde labels overeenkomen met werkelijke labels.</p>
<p><strong>Regressie</strong> behandelt de doelvariabele als een numerieke
variabele. Een regressiemodel geeft een continue numerieke voorspelling terug,
die tussen waargenomen doelwaarden kan liggen. MAE, RMSE en R² beschrijven
de numerieke afstand tussen voorspellingen en werkelijke waarden.</p>
<p>Wanneer doelwaarden geordend zijn, kan de afstand tussen voorspellingen
van belang zijn: een voorspelling van een nabije waarde kan een kleinere fout
zijn dan een voorspelling van een ver verwijderde waarde. MAE en RMSE houden
rekening met die afstand, in tegenstelling tot gewone nauwkeurigheid.
Classificatie voorspelt echter afzonderlijke labels en regressie continue waarden.</p>

<h3>Hoe de gegevensverdeling en kruisvalidatie werken</h3>
<p>De testset blijft buiten de kruisvalidatie en wordt gebruikt voor de
uiteindelijke testresultaten. Kruisvalidatie wordt uitsluitend op de
trainingsset uitgevoerd. Bij K-fold-kruisvalidatie wordt de trainingsdata
verdeeld in folds. Iedere fold wordt één keer als validatiefold gebruikt;
de overige folds dienen om het model te trainen. Het gemiddelde vat de
prestaties over folds samen; de standaarddeviatie geeft aan hoeveel de
scores tussen folds varieerden.</p>
<p>Voor classificatie wordt <code>StratifiedKFold</code> gebruikt. Deze
methode probeert de klassenverhoudingen in iedere fold te behouden. Voor
regressie wordt gewone <code>KFold</code> gebruikt. Beide methoden schudden
de gegevens met de ingestelde random state. Kruisvalidatie geeft inzicht in
de consistentie op de trainingsgegevens; de afzonderlijke testset levert
een onafhankelijke eindevaluatie.</p>

<h3>Kenmerkschaling en datalekken</h3>
<p>Sommige algoritmen zijn gevoelig voor de schaal van invoerkenmerken.
Voor deze modellen plaatst het project <code>StandardScaler</code> en het
model samen in een scikit-learn-pipeline. Omdat de pipeline binnen de
kruisvalidatie wordt geëvalueerd, wordt de scaler alleen op het trainingsdeel
van iedere fold aangepast. Zo wordt voorkomen dat informatie uit de
validatiefold in de schaling terechtkomt. Boomgebaseerde modellen worden
doorgaans zonder standaardisering gebruikt.</p>
<div class="formula">
z = (x − μ<sub>training</sub>) / σ<sub>training</sub>
</div>

<h3>Classificatiemaatstaven</h3>
<ul>
<li><strong>Nauwkeurigheid (accuracy):</strong> het aandeel testobservaties
waarvoor de voorspelde klasse exact overeenkomt met de werkelijke klasse.</li>
<li><strong>Precisie:</strong> van de observaties die aan een klasse zijn
toegewezen, welk deel correct is. Gewogen precisie weegt klassen op basis
van hun support.</li>
<li><strong>Recall:</strong> van de observaties die werkelijk tot een klasse
behoren, welk deel wordt herkend. Gewogen recall gebruikt support als gewicht.</li>
<li><strong>Gewogen F1:</strong> het naar support gewogen gemiddelde van de
F1-scores per klasse. F1 combineert precisie en recall via hun harmonisch gemiddelde.</li>
<li><strong>Macro-F1:</strong> het ongewogen gemiddelde van de F1-scores
van alle afzonderlijke klassen. Iedere klasse telt even zwaar mee.</li>
<li><strong>Confusiematrix:</strong> een tabel met aantallen die werkelijke
en voorspelde klassen vergelijkt. Rijen zijn werkelijke labels en kolommen
voorspelde labels. De diagonaal bevat correcte voorspellingen.</li>
</ul>
<div class="formula">
<strong>Precisie</strong> = TP / (TP + FP)<br>
<strong>Recall</strong> = TP / (TP + FN)<br>
<strong>F1</strong> = 2 × (Precisie × Recall) / (Precisie + Recall)
</div>
<p>Gewogen maatstaven worden sterker beïnvloed door klassen met veel
observaties. Bij macro-F1 tellen zeldzame en veelvoorkomende klassen even
zwaar. Een verschil tussen gewogen F1 en macro-F1 kan erop wijzen dat de
prestaties per klasse uiteenlopen. Bekijk de resultaten per klasse en de
confusiematrices om te zien waar die verschillen optreden.</p>

<h3>Regressiemaatstaven</h3>
<ul>
<li><strong>MAE (Mean Absolute Error):</strong> het gemiddelde van de
absolute verschillen tussen voorspelde en werkelijke doelwaarden.</li>
<li><strong>RMSE (Root Mean Squared Error):</strong> de wortel uit de
gemiddelde gekwadrateerde voorspellingsfout. Grote fouten hebben hierdoor
meer invloed op RMSE dan op MAE.</li>
<li><strong>R² (determinatiecoëfficiënt):</strong> geeft aan hoe goed de
voorspellingen de variatie in de doelvariabele verklaren ten opzichte van
een basisvoorspelling met het gemiddelde. Een waarde dichter bij 1 wijst
op een betere aansluiting; een negatieve testwaarde betekent dat het model
slechter presteert dan de gemiddelde basisvoorspelling.</li>
</ul>
<div class="formula">
<strong>MAE</strong> = (1 / N) × Σ |y<sub>i</sub> − ŷ<sub>i</sub>|<br>
<strong>RMSE</strong> = √[(1 / N) × Σ (y<sub>i</sub> − ŷ<sub>i</sub>)²]<br>
<strong>R²</strong> = 1 − [Σ(y<sub>i</sub> − ŷ<sub>i</sub>)² / Σ(y<sub>i</sub> − ȳ)²]
</div>
<p>Voor MAE en RMSE geldt: hoe lager de waarde, hoe kleiner de fout. Voor
R² geldt: hoe hoger de waarde, hoe beter de aansluiting op de gegevens ten
opzichte van de basisvoorspelling. R² kan op afzonderlijke testgegevens
negatief zijn en is niet het percentage correcte voorspellingen.</p>

<h3>Classificatie en regressie eerlijk vergelijken</h3>
<p>De gecombineerde vergelijking rapporteert MAE en RMSE voor beide
taaktypen op dezelfde testobservaties. Classifiers geven afzonderlijke
klassenlabels terug. Regressievoorspellingen blijven continu en worden
<strong>niet afgerond</strong> voordat MAE en RMSE worden berekend. De
vergelijking geeft inzicht in numerieke fouten, maar maakt classificatie
en regressie niet tot dezelfde taak. Bekijk ook de classificatiemaatstaven,
resultaten per klasse en confusiematrices.</p>

<h3>Metingen van uitvoeringstijden</h3>
<p>De tabel met uitvoeringstijden maakt onderscheid tussen de verstreken
kloktijd voor de volledige kruisvalidatie en de gemiddelde training- en
scoretijden per fold die scikit-learn rapporteert. Ook worden de tijd voor
het trainen van het definitieve model op de volledige trainingsset en de
voorspeltijd op de testset weergegeven. De totale uitvoeringstijd is de
som van de kruisvalidatieduur, definitieve trainingstijd en voorspeltijd.</p>
<p>Uitvoeringstijden hangen af van de computer, beschikbare processorkracht,
softwareversies, gegevensomvang, modelinstellingen en parallelle uitvoering.
Het zijn metingen van deze uitvoering en geen universele snelheidswaarborgen.
De kloktijd van de volledige kruisvalidatie en gemiddelde foldtijden zijn
verschillende metingen en mogen niet als dezelfde grootheid worden opgeteld.</p>

<h3>De grafieken begrijpen</h3>
<ul>
<li><strong>Classificatievergelijking:</strong> vergelijkt modellen met
gewogen F1. Hogere waarden zijn beter.</li>
<li><strong>Regressievergelijking:</strong> vergelijkt MAE en RMSE. Lagere
waarden zijn beter.</li>
<li><strong>Werkelijk versus voorspeld:</strong> toont de werkelijke
testwaarden tegenover de voorspellingen van het regressiemodel met de
laagste MAE op de testset. Punten dichter bij de diagonaal hebben kleinere fouten.</li>
<li><strong>Confusiematrices:</strong> tonen de verdeling van correcte en
onjuiste klassevoorspellingen voor iedere classifier.</li>
<li><strong>Kenmerkbelangrijkheid:</strong> toont, indien beschikbaar, de
belangrijkheidswaarden die een getraind boomgebaseerd model beschikbaar
stelt. Deze waarden beschrijven het interne belang in het model en bewijzen
geen oorzakelijk verband.</li>
</ul>

<h3>Modelrangschikkingen interpreteren</h3>
<p>Er bestaat geen enkele maatstaf die alle aspecten van modelprestaties
beschrijft. Gebruik bij classificatie gewogen F1 samen met nauwkeurigheid,
macro-F1, maatstaven per klasse en confusiematrices. Gebruik bij regressie
MAE en RMSE samen en betrek R² bij de interpretatie. Vergelijk de
kruisvalidatieresultaten met de testresultaten. Een groot verschil kan
betekenen dat de prestaties gevoelig zijn voor de gekozen gegevensverdeling,
maar verklaart op zichzelf niet waarom.</p>
<p>Houd bij de modelkeuze ook rekening met uitvoeringstijd en de vraag of
het voorspelgedrag past bij het beoogde gebruik. Het model met de kleinste
numerieke fout is niet automatisch voor iedere toepassing de beste keuze.</p>

<h3>Beperkingen en zorgvuldige interpretatie</h3>
<ul>
<li>Dit is een experimentele vergelijking van modellen en geen gevalideerd
productiesysteem voor besluitvorming.</li>
<li>Resultaten hangen af van de dataset, geselecteerde kenmerken,
train-/testverdeling, random seed, modelinstellingen en softwareomgeving.</li>
<li>De testset is één afzonderlijke steekproef. Andere verdelingen of
externe gegevens kunnen andere resultaten opleveren.</li>
<li>MAE en RMSE beschrijven niet ieder aspect van classificatie, vooral
niet wanneer klassenlabels een betekenisvolle volgorde hebben.</li>
<li>Het project evalueert de ingestelde modellen; hyperparameteroptimalisatie
maakt niet noodzakelijk deel uit van deze werkwijze.</li>
<li>Kenmerkbelangrijkheid is geen causale verklaring. Aanvullende methoden,
zoals permutation importance of SHAP, kunnen nodig zijn voor verdere uitleg.</li>
</ul>

<h3>Reproduceerbaarheid</h3>
<p>Het project gebruikt een vaste random state voor de train-/testverdeling,
het schudden bij kruisvalidatie en waar toepasselijk stochastische modellen.
Reproduceerbaarheid kan desondanks afhangen van pakketversies en de
uitvoeringsomgeving. Leg de softwareomgeving en configuratie samen met de
resultaten vast wanneer exacte reproduceerbaarheid belangrijk is.</p>
<p><strong>Huidige uitvoering:</strong> {dataset.number_of_observations}
voorbewerkte observaties, {dataset.number_of_features} invoerkenmerken en
{len(dataset.y_test)} afzonderlijke testobservaties.</p>
</section>
""")

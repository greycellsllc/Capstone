# Module_24
UC Berkeley AI and ML - Module 24 Capstone Project Assignment 24.1

The following files are important to this assignment:
1. Capstone_Nesper_Final.ipynb
2. properties_comps.csv
3. renovate_projects.csv
4. real_world_properties_comps.csv
5. real_world_renovate.csv

Inside the Notebooks file “Capstone_Nesper_Final.ipynb”, there is a sub-directory /content/ included in the file name for each datafile, for example for the “properties_comps.csv” file the name specified in the pd.read_csv statement is /content/ properties_comps.csv. This may need to be modified if the file is relocated to a different directory. The best way to ensure that all cells are properly executed is to Run All cells. Some cells can be executed individually, but not all cells.
Note: In the notebook “Capstone_Nesper_Final.ipynb” I have included blocks of documentation about the Project rationale as well as the coding strategies used.

The Data:

In my explanation of the data files below, I refer to a “target property”. This is a specific property for which renovations are required, and this property will be used as an example for a typical case for usage of the models presented in this project.

There are 4 data files for this Project:
1)	properties_comps.csv : this file contains properties that are located in the general vicinity of the target property. A set of properties will be chosen as “comps” or comparables from this file. This file was constructed as a result of research performed by myself with the help of a few local realtors. This file will be used for training and testing.
2)	renovate_projects.csv : this file contains renovation projects that have been performed in the same city as the target property. The properties in this file are from a larger area than the properties_comps.csv file, however all properties in both files are in Houston Texas. This file was assembled by me with the valuable assistance of 2 construction/maintenance builders in the area whom I have known for over a decade. This file will be used for training and testing.
3)	real_world_properties_comps.csv : this file contains “real world” comp properties data that will be processed by the trained Logistic Regression model.
4)	real_world_renovate.csv : this file contains “real world” renovation projects data that will be processed by the Linear Regression and SVR models.

The datafiles used in this project are not extremely large by design. It is typical that when selecting comparable properties that a set of properties in the surrounding area would be used. This restricts how large the dataset can get. The properties_comps.csv dataset has 229 rows (samples) that are from the same zip-code as the target property.

The renovate_projects.csv dataset has 400 rows (samples). The records in this dataset span 2 zip code areas; the zip-code of the target property and an adjacent zip code. This dataset could grow by adding additional adjacent and/or close zip-codes, however it would likely still be less than 1000 records.

The features for each dataset are documented in the notebook and so I will not repeat them here.

Use Case:

The use case involves models that can be used to analyze investment property renovations with respect to cost and potential return on investment measured by difference in pre-renovation property value and predicted post-renovation property value. A specific example is a small apartment building with 5 units located in Houston Texas that requires some amount of renovation. I refer to this as the target property. I will also consider a set of comparable properties to the target property.

Project Workflow:

The workflow of this project is as follows:
1)	Gather and verify data for properties_comps.csv dataset that will be used to train and test a Logistic Regression model.
2)	Gather and verify data for renovate_projects.csv dataset that will be used to train and test Linear Regression and SVR models.
3)	The first goal is to establish a set of “comparable” properties relative to the “target property”. The Logistic Regression Classifier is used for this task.
4)	Run a baseline using DummyClassifier()to get baseline scores.
5)	Analyze results of the Logistic Regression using a Confusion Matrix and pipeline R2 scores for train and test.
6)	Utilize a dataset of property renovation projects to assess the influence property renovation items (features) have on the valuation of the property post-renovation. Liner Regression and Support Vector Regression (SVR) are used for this task.
7)	Analyze results of Linear Regression and SVR to determine which features that represent property renovation items have the most impact on post-renovation property valuation. Linear Regression Coefficients and SVR Permutation Importance are used for this task.
8)	Analyze results of Linear Regression and SVR training and testing using the feature analysis described above as well as Mean Squared Error (MSE), Root Mean Squared Error (RMSE), Mean Absolute Error (MAE) and R-squared (R2) metrics.
9)	Use real world data to run and select comparable properties and then assess those properties with respect to how renovations influence the post-renovation property value.
10)	Create real_world_properties_comps.csv file based on results from Logistic Regression prediction.
11)	Create real_world_renovate.csv file based on results from the Logistic Regression prediction and selection of properties.
12)	Use Logistic Regression to predict and define a set of comparable properties.
13)	Use SVR to predict the post-renovation value of the target property and its comparable properties.
14)	Analyze and display results.

Model Selection and Training:

I chose Logistic Regression to classify a set of properties that are comparables to the target property. Two classes were defined: “comparable” and “not comparable”. The dataset is imbalanced and this is displayed in a plotly bar plot in the notebook (3% and 97%, respectively). I used StandardScaler() and OneHotEncoder() as a Preprocessor in the classifier pipeline. To measure the performance of the Logistic Regression, I used a Confusion Matrix that classified 45 correctly and 1 False Negative. There is additional explanation in the notebook under the Confusion Matrix. I also used a Dummy Classifier as a baseline. The baseline train score was 0.9726 and the test score was 0.9565. The scores from Logistic Regression were train 1.0 and test 0.9782. They may look like an over-fit, but given the small datasets that will be typical to solve this type of problem and the imbalance of the classes, I was satisfied with this result.

To evaluate the renovation packages of properties I initially chose Linear Regression. I started with small datasets and gradually increased the amount of data. The Linear Regression Coefficients did not look like what I expected and research brought me to the conclusion that feature correlation and outliers were influencing the results. I have written more about this in the notebook under the table of Linear Regression Coefficients.
For scoring I used MSE, RMSE, MAE and R2; these metrics are also displayed in the notebook. I used a plotly scatter plot to display test predictions as measured against actual values as a percentage (%). The 0 line on the plot indicates an exact match; above 0 indicates pred > actual; below 0 indicates pred < actual. I also show a plot of actual vs pred in $ terms. This plot is underneath the % plot in the notebook.

I defined a param_grid for SVR (Support Vector Regressor) and used a pipeline inside of GridSearchCV to explore the parm settings in the param_grid. The best params were chosen by GridSearchCV as: c = 0.1; gamma = 0.001; kernel = “linear”. Collectively this allowed for a smoother regression line. There is more documentation about the chosen hyperparameters and MSE, RMSE, MAE and R2 SVR scores in the notebook.
Note: The code in the notebook for training SVR have been set to the best params to minimize the compute time. The best params ran 4-4.5 minutes on my laptop in a Colab environment. The full set of parameters ran in excess of 20 minutes.
The Permutation Importance from SVR looked much better than the Linear Regression Coefficients. For example, pre_val (pre-reno valuation), add_qtr (add quarters), windows, bathrm and roof were the top 5. See the SVR Permutation Importance table in the notebook. I also produced the same 2 plots for SVR as I did for Linear Regression: “% Differences for Test Samples” and “$ Actual vs Predicted Values”. 

Business Case Analysis:

The Logistic Regression model classified 5 properties as a group of comparable properties. The properties selected were all multi-family properties located in the same zip-code. Each of these properties had a list of renovations to be evaluated.

A renovations file for the 5 comp properties was created and run on the trained SVR model. The result produced a post-renovation value for each of the properties. 
Additional columns were then created and added to the real_world_renovate.csv file represented as the rw_renovate DataFrame in the notebook as follows:

a) post_val : post renovation property valuation

b) rw_invest : $ amount of renovation investment

c) ROI : ((post_val / (rw_invest + pre_val)) – 1.0) * 100

The Comp Properties ROI Data are displayed in a table plot near the bottom of the notebook.

A plotly bar plot displays the % ROI as calculated in the formula above. Of the 5 properties, 2 have predicted ROI in excess of the investment (109% and 103%), and 3 have ROI that range from 87% to 92% of the investment.

Keep in mind each property was evaluated for one package of renovation items. The package of items can be altered and can therefore affect results. Getting to the right package of items is an iterative process.
Given there are 18 features in the renovate_projects.csv dataset that can influence valuation there are 262,143 combinations of items/features that can be created. The number of features can be increased to consider additional items. This of course would change the number of possible combinations.

Follow-ups:

More data can always help. Collecting more train/test data will yield better prediction results.
A broader collection of data may also help. The renovation data spanned 2 zip codes. Adding 2 or 3 additional zip codes would help. This would also more broadly diversify the price range of the properties.
Additional research with respect to regressors may also help, although it did seem that SVR was well suited to this type of problem.

Many factors need to be considered when it comes to real estate. Not the least of which are mortgage finance rates, inflation trends and the general rising cost of housing across most big cities in the US. Multi-family housing is tricky because when you get over 4 units the property is generally classified as “commercial” which limits mortgage finance options and usually has higher interest rates than single family financing. On the positive side, if you are a landlord, rents are increasing and this of course pushes the overall property valuation up. As previously mentioned, 3 of the 5 comp properties had a post-renovation value that did not entirely cover the renovation investment. This, however does not consider intangibles like the property is very likely more attractive post renovation and would have an advantage in the market place and may sell faster than other similar properties.

Please let me know if there are any follow-up questions.

All the best,
David Nesper

DAVID.NESPER@GREYCELLSLLC.COM

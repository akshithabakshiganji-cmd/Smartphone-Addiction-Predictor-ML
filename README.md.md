📱 Smartphone Addiction Predictor-ML



&#x20;An Interactive Machine Learning-Based Smartphone Addiction Prediction System



📌 Project Overview



Smartphone Addiction Predictor-ML is an interactive web application developed to analyze smartphone usage patterns and predict the risk of smartphone addiction using Machine Learning.



The application collects user information and smartphone usage habits, processes the inputs, and uses a Neural Network model to generate an addiction prediction.



It also provides graphical analysis, feature-wise risk contributions, personalized recommendations, prediction history, and an analytics dashboard.



The system uses a dataset containing 7,500 records and performs model training directly in the browser.



&#x20;🎯 Problem Statement



Excessive smartphone usage can affect daily routines, sleep patterns, productivity, and academic or work performance.



This project aims to analyze smartphone usage behaviour and provide users with an understanding of their usage patterns through a machine-learning-based prediction system.



&#x20;🎯 Objectives



\- Analyze smartphone usage behaviour and patterns.

\- Predict smartphone addiction risk using a Neural Network.

\- Identify usage patterns contributing to addiction risk.

\- Provide graphical insights and personalized recommendations.

\- Maintain prediction history for reviewing previous assessments.

🛠️ Technologies Used



Technology                       Purpose 



&#x20;HTML5                           Web page structure 

&#x20;CSS3                            Styling and responsive user interface 

&#x20;JavaScript                      Application logic and functionality 

&#x20;Neural Network                  Addiction prediction 

&#x20;Backpropagation                 Model training 

&#x20;Chart.js                        Graphical data visualization 

&#x20;LocalStorage                    Saving model information and prediction history 



📊 Dataset Description



The project uses a dataset containing 7,500 smartphone usage records.



The dataset includes demographic and behavioural information.



Features Used



1\. Age

2\. Gender

3\. Daily Screen Time

4\. Social Media Usage

5\. Gaming Hours

6\. Work/Study Hours

7\. Sleep Hours

8\. Notifications Per Day

9\. App Opens Per Day

10\. Weekend Screen Time

11\. Stress Level

12\. Academic/Work Impact



The dataset is included in `dataset.js`.



🧠 Machine Learning Methodology



The project implements a feedforward Neural Network trained using Backpropagation.



&#x20;Neural Network Architecture



12 → 20 → 12 → 1



\- Input Layer: 12 neurons

\- First Hidden Layer: 20 neurons

\- Second Hidden Layer: 12 neurons

\- Output Layer: 1 neuron



Training Process



1\. Dataset preprocessing and feature normalization.

2\. Encoding of categorical variables.

3\. Shuffling of dataset records.

4\. Splitting the dataset into 80% training data and 20% testing data.

5\. Training the Neural Network for 30 epochs.

6\. Evaluating the model using accuracy, precision, and recall.

7\. Saving trained model weights and evaluation metrics in browser LocalStorage.



The neural network uses ReLU activation in hidden layers and Sigmoid activation in the output layer.



&#x20;✨ Key Features



**1. Addiction Prediction**

Analyzes user-provided smartphone usage information and generates a prediction.



**2. Neural Network Training**

Trains the model using the available dataset and displays training progress.



**3. Risk Analysis**

Displays overall risk scores and feature-wise risk contributions.



**4. Threshold Frequency Analysis**

Compares user values with dataset-based thresholds and displays different risk zones.



**5. Personalized Recommendations**

Provides suggestions based on the user's smartphone usage patterns.



**6. Prediction History**

Automatically saves previous assessments in browser LocalStorage.



**7. Analytics Dashboard**

Displays dataset statistics, addiction-level distributions, and model performance information.



**8. Reports and Visualization**

Provides graphical reports, comparison charts, filtering, and PDF export functionality.



📁 Project Structure

text

Smartphone-Addiction-Predictor-ML/

│

├── index.html

├── predictor.html

├── dashboard.html

├── reports.html

├── dataset.js

├── ml-engine.js

└── README.md





⚙️ Installation and Execution



&#x20;Prerequisites



\- A modern web browser.

\- Python installed (for the local HTTP server).

\- Internet connection for externally hosted Chart.js and Google Fonts resources.



&#x20;**Step 1: Clone the Repository**



bash

git clone https://github.com/akshithabakshiganji-cmd/Smartphone-Addiction-Predictor-ML





&#x20;**Step 2: Navigate to the Project Folder**



bash

cd Smartphone-Addiction-Predictor-ML





**Step 3: Start a Local Server**



bash

py -m http.server 8000





Alternatively, use the Live Server extension in Visual Studio Code.



&#x20;**Step 4: Open the Application**



Visit:



text

http://localhost:8000





The home page will open. Navigate through the Predictor, Dashboard, and Reports sections.



**Step 5: Train the Model**



Open the Predictor page.



On the first visit, the application trains the Neural Network using the dataset and saves the trained model in browser LocalStorage.



Once training is complete, enter the required information and click the Analyze button to generate a prediction.



▶️ Sample Execution



1\. Open the application home page.

2\. Navigate to the Predictor section.

3\. Allow the Neural Network training process to complete.

4\. Enter demographic information and smartphone usage details.

5\. Submit the information for analysis.

6\. View the addiction prediction, risk score, graphical analysis, and personalized recommendations.

7\. Visit the Reports page to view saved assessments.

8\. Visit the Dashboard to explore dataset statistics and analytics.



📸 Screenshots

![Home](Home.png.png)
![Home1](Home1.png.png)
![Home2](Home2.png.png)
![Home3](Home3.png.png)

![Predict](Predict.png.png)
![Predict1](Predict1.png.png)
![Predict2](Predict2.png.png)
![Predict3](Predict3.png.png)

![Result](Result.png.png)
![result1](result1.png.png)
![result2](result2.png.png)
![result3](result3.png.png)
![result4](result4.png.png)
![result5](result5.png.png)
![result16](result6.png.png)
![result7](reesult7.png.png)
![result8](result7.png.png)

![report](report.png.png)
![report1](report1.png.png)

![dashboard](dashboard.png.png)
![dashboard1](dashboard1.png.png)
![dashboard2](dashboard2.png.png) 
![dashboard4](dashboard4.png.png) 
![dashboard5](dashboard5.png.png)
![dashboard6](dashboard6.png.png)
![dashboard7](dashboard7.png.png)

![localstorage](localstorage.png.png)









💾 Data Storage



The application uses browser LocalStorage to store:



\- Trained Neural Network weights.

\- Model evaluation metrics.

\- User prediction history.



No backend server or external database is included in the current project.



Saved information is browser-specific and is not automatically synchronized across devices.



⚠️ Disclaimer



This project is developed for educational and academic purposes. Its predictions are based on the available dataset and implemented model and should not be treated as a medical diagnosis.



🚀 Future Enhancements



\- Integration with a backend and database.

\- User authentication and profile management.

\- Cloud-based storage and report management.

\- Improved model evaluation and validation.

\- Enhanced prediction and analytics features.



&#x20;👩‍💻 Project Information



Project Title: Smartphone Addiction Predictor using Machine Learning



Project Category: Machine Learning / Web Application



Project Type:Academic Project



Developed By: Akshitha Bakshiganji and team 







If you find this project useful, feel free to explore the repository and its features.


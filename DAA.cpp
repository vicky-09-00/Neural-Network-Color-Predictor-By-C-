#include <iostream>
#include <cmath>
#include <cstdlib>
using namespace std;

#define INPUT 3
#define HIDDEN 5
#define OUTPUT 5
#define LR 0.1
#define EPOCHS 5000

double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

double dsigmoid(double y) {
    return y * (1 - y);
}

// Training data (RGB normalized 0-1)
double train_input[5][3] = {
    {1, 0, 0},    // Red
    {0, 1, 0},    // Green
    {0, 0, 1},    // Blue
    {0, 0, 0},    // Dark
    {1, 1, 1}     // Light
};

double train_output[5][5] = {
    {1,0,0,0,0},  // Red
    {0,1,0,0,0},  // Green
    {0,0,1,0,0},  // Blue
    {0,0,0,1,0},  // Dark
    {0,0,0,0,1}   // Light
};

int main() {

    double w1[INPUT][HIDDEN];
    double w2[HIDDEN][OUTPUT];

    // Random weight initialize
    for(int i=0;i<INPUT;i++)
        for(int j=0;j<HIDDEN;j++)
            w1[i][j] = (double)rand()/RAND_MAX;

    for(int i=0;i<HIDDEN;i++)
        for(int j=0;j<OUTPUT;j++)
            w2[i][j] = (double)rand()/RAND_MAX;

    // Training
    for(int epoch=0; epoch<EPOCHS; epoch++) {
        for(int s=0; s<5; s++) {

            double hidden[HIDDEN] = {0};
            double output[OUTPUT] = {0};

            // Input → Hidden
            for(int j=0;j<HIDDEN;j++){
                for(int i=0;i<INPUT;i++)
                    hidden[j] += train_input[s][i] * w1[i][j];
                hidden[j] = sigmoid(hidden[j]);
            }

            // Hidden → Output
            for(int k=0;k<OUTPUT;k++){
                for(int j=0;j<HIDDEN;j++)
                    output[k] += hidden[j] * w2[j][k];
                output[k] = sigmoid(output[k]);
            }

            // Backpropagation
            double output_error[OUTPUT];
            double hidden_error[HIDDEN];

            for(int k=0;k<OUTPUT;k++)
                output_error[k] = (train_output[s][k] - output[k]) * dsigmoid(output[k]);

            for(int j=0;j<HIDDEN;j++){
                hidden_error[j] = 0;
                for(int k=0;k<OUTPUT;k++)
                    hidden_error[j] += output_error[k] * w2[j][k];
                hidden_error[j] *= dsigmoid(hidden[j]);
            }

            // Update weights Hidden→Output
            for(int j=0;j<HIDDEN;j++)
                for(int k=0;k<OUTPUT;k++)
                    w2[j][k] += LR * output_error[k] * hidden[j];

            // Update weights Input→Hidden
            for(int i=0;i<INPUT;i++)
                for(int j=0;j<HIDDEN;j++)
                    w1[i][j] += LR * hidden_error[j] * train_input[s][i];
        }
    }

    cout << "Training Completed!\n";

    // Testing
    double r,g,b;
    cout << "Enter R G B values (0-255): ";
    cin >> r >> g >> b;

    r/=255.0; g/=255.0; b/=255.0;

    double hidden[HIDDEN] = {0};
    double output[OUTPUT] = {0};

    // Forward pass
    for(int j=0;j<HIDDEN;j++){
        hidden[j] = r*w1[0][j] + g*w1[1][j] + b*w1[2][j];
        hidden[j] = sigmoid(hidden[j]);
    }

    for(int k=0;k<OUTPUT;k++){
        for(int j=0;j<HIDDEN;j++)
            output[k] += hidden[j]*w2[j][k];
        output[k] = sigmoid(output[k]);
    }

    int maxIndex = 0;
    for(int i=1;i<OUTPUT;i++)
        if(output[i] > output[maxIndex])
            maxIndex = i;

    string labels[5] = {"Red","Green","Blue","Dark","Light"};

    cout << "Predicted Color: " << labels[maxIndex] << endl;

    return 0;
}

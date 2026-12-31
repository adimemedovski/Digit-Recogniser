#include <raylib.h>
#include "neuralNetwork.hpp"
#include <fstream>
#include <iostream>

constexpr size_t MULTIPLE = 30;
constexpr size_t WINDOW_WIDTH = 28 * MULTIPLE;
constexpr size_t WINDOW_HEIGHT = 28 * MULTIPLE; 

void renderCanvas(std::vector<double> canvas) {
    for (int i = 0; i < 784; i++) {
        int row = i / 28;
        int col = i % 28;

        int x = col * MULTIPLE;
        int y = row * MULTIPLE;

        uint8_t intensity = canvas[i];

        Color colour = {
            intensity,
            intensity,
            intensity,
            255
        };

        DrawRectangle(x, y, MULTIPLE, MULTIPLE, colour);
    }
}

std::vector<double> normalise(std::vector<double> canvas) {
    std::vector<double> result(canvas.size(), 0.0f);
    for (size_t i = 0; i < canvas.size(); i++) {
        result[i] = (double) canvas[i] / (double) 255.0f;
    }

    return result;
}

size_t getMaxIndex(m::Matrix activatedValues) {
    double max = activatedValues.matrix[0];
    size_t result = 0;

    for (size_t i = 0; i < activatedValues.size; i++) {
        if (activatedValues.matrix[i] > max) {
            result = i;
            max = activatedValues.matrix[i];
        }
    }

    return result;
}

void handleUserInput(std::vector<double>* canvas) {
    if (IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
        int mx = GetMouseX();
        int my = GetMouseY();

        if (mx >= 0 && mx <= WINDOW_WIDTH && my >=0 && my <= WINDOW_HEIGHT) {
            int col = mx / MULTIPLE;
            int row = my / MULTIPLE;
            int index = row * 28 + col;

            int topIndex         = (row + 1) * 28 + col;
            int topLeftIndex     = (row + 1) * 28 + (col - 1); 
            int topRightIndex    = (row + 1) * 28 + (col + 1); 
            int leftIndex        = row * 28 + (col - 1); 
            int bottomLeftIndex  = (row - 1) * 28 + (col - 1);
            int bottomIndex      = (row - 1) * 28 + col;
            int bottomRightIndex = (row - 1) * 28 + (col + 1);
            int rightIndex       = row * 28 + (col + 1);
            

            canvas -> at(index)            = 255.0;
            canvas -> at(topIndex)         = (double) 255.0 / 2.0;
            canvas -> at(topLeftIndex)     = (double) 255.0 / 4.0;
            canvas -> at(topRightIndex)    = (double) 255.0 / 4.0;
            canvas -> at(leftIndex)        = (double) 255.0 / 2.0;
            canvas -> at(bottomLeftIndex)  = (double) 255.0 / 4.0;
            canvas -> at(bottomIndex)      = (double) 255.0 / 2.0;
            canvas -> at(bottomRightIndex) = (double) 255.0 / 4.0;
            canvas -> at(rightIndex)       = (double) 255.0 / 2.0;
        }
    }
}

int main(void) {
    std::ifstream file("model.bin", std::ios::binary);

    std::vector<double> W1(10 * 784, 0.0f);
    std::vector<double> B1(10 * 1  , 0.0f);
    std::vector<double> W2(10 * 10 , 0.0f);
    std::vector<double> B2(10 * 1  , 0.0f);

    file.read(
        reinterpret_cast<char*>(W1.data()),
        sizeof(double) * W1.size()
    );

    file.read(
        reinterpret_cast<char*>(B1.data()),
        sizeof(double) * B1.size()
    );

    file.read(
        reinterpret_cast<char*>(W2.data()),
        sizeof(double) * W2.size()
    );

    file.read(
        reinterpret_cast<char*>(B2.data()),
        sizeof(double) * B2.size()
    );

    HiddenLayer hiddenLayer  = HiddenLayer(W1, B1);
    OuterLayer  outerLayer   = OuterLayer (W2, B2);

    InitWindow(WINDOW_WIDTH, WINDOW_HEIGHT, "Digit Recogniser");
    SetTargetFPS(60);

    std::vector<double> canvas(28 * 28, 0.0f);

    size_t predictedDigit = 0;
    while (!WindowShouldClose()) {
        BeginDrawing();

        ClearBackground(BLACK);
        handleUserInput(&canvas);
        renderCanvas(canvas);

        if (IsKeyPressed(KEY_ENTER)) {
            std::vector<double> image = normalise(canvas);
            hiddenLayer.feedInput(image);
            outerLayer.feedInput(hiddenLayer.activatedValues);
            predictedDigit = getMaxIndex(outerLayer.activatedValues);
            std::fill(canvas.begin(), canvas.end(), 0);
        }

        DrawText(TextFormat("Predicted Digit: %i", predictedDigit), 50, WINDOW_HEIGHT - 40, 30, WHITE);

        EndDrawing();
    }
}

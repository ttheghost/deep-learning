#include <iostream>

#include "dl/dl.h"

int main() {
  dl::Tensor<float> input({1, 28, 28});
  input.fill(1.0f);

  std::cout << "CNN demo scaffold\n";
  std::cout << "Tensor ndim: " << input.ndim() << "\n";
  std::cout << "Tensor size: " << input.size() << "\n";

  return 0;
}
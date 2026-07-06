#pragma once
#include "tensor.hpp"

namespace dl {
  template<typename T>
    requires std::is_arithmetic_v<T>
  class Layer {
  public:
    virtual ~Layer() = default;

    virtual Tensor<T> forward(const Tensor<T> &input) = 0;

    virtual Tensor<T> backward(const Tensor<T> &grad_output, double learning_rate) = 0;
  };
}

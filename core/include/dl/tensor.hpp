/**
 * @file tensor.hpp
 * @brief Tensor class for multi-dimensional arrays
 */

#pragma once
#include <algorithm>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace dl {
  template<typename T>
    requires std::is_arithmetic_v<T>
  class Tensor {
    std::vector<size_t> shape_;
    size_t size_;
    std::vector<size_t> strides_;
    std::shared_ptr<T[]> data_;

    static std::vector<size_t> compute_strides(const std::vector<size_t> &shape) {
      std::vector<size_t> strides(shape.size(), 1);
      if (shape.empty()) {
        return strides;
      }

      for (size_t i = shape.size(); i-- > 1;) {
        strides[i - 1] = strides[i] * shape[i];
      }

      return strides;
    }

    static size_t calculate_size(const std::vector<size_t> &shape) {
      if (shape.empty()) return 0;
      return std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies());
    }

    [[nodiscard]] size_t flat_index(const std::initializer_list<size_t> &indices) const {
      if (indices.size() != shape_.size()) {
        throw std::invalid_argument("Number of indices doesn't match tensor dimensions");
      }

      size_t flat = 0;
      size_t dimension = 0;
      for (const size_t index: indices) {
        if (index >= shape_[dimension]) {
          throw std::out_of_range("Index out of bounds in dimension " + std::to_string(dimension));
        }
        flat += index * strides_[dimension];
        ++dimension;
      }
      return flat;
    }

  public:
    explicit Tensor(const std::initializer_list<size_t> &shape)
      : shape_(shape), size_(calculate_size(shape_)),
        strides_(compute_strides(shape_)),
        data_(std::make_shared<T[]>(size_)) {
      fill(0);
    }

    Tensor(const Tensor &other) = default;

    Tensor &operator=(const Tensor &other) = default;

    Tensor(Tensor &&other) noexcept
      : shape_(std::move(other.shape_)), size_(std::exchange(other.size_, 0)),
        strides_(std::move(other.strides_)), data_(std::move(other.data_)) {
    }

    Tensor &operator=(Tensor &&other) noexcept {
      if (this != &other) {
        shape_ = std::move(other.shape_);
        size_ = std::exchange(other.size_, 0);
        strides_ = std::move(other.strides_);
        data_ = std::move(other.data_);
      }
      return *this;
    }

    Tensor clone() const {
      if (size_ == 0) return Tensor(shape_);
      Tensor cloned(shape_);
      std::copy_n(data_.get(), size_, cloned.data_.get());
      return cloned;
    }

    void fill(T value) {
      std::fill_n(data_.get(), size_, value);
    }

    T &at(const std::initializer_list<size_t> &indices) {
      return data_[flat_index(indices)];
    }

    const T &at(const std::initializer_list<size_t> &indices) const {
      return data_[flat_index(indices)];
    }

    T &operator[](size_t idx) {
      if (idx >= size_) {
        throw std::out_of_range("Index out of bounds");
      }
      return data_[idx];
    }

    const T &operator[](size_t idx) const {
      if (idx >= size_) {
        throw std::out_of_range("Index out of bounds");
      }
      return data_[idx];
    }

    [[nodiscard]] const std::vector<size_t> &shape() const { return shape_; }
    [[nodiscard]] const std::vector<size_t> &strides() const { return strides_; }
    [[nodiscard]] size_t size() const { return size_; }
    [[nodiscard]] size_t ndim() const { return shape_.size(); }
    [[nodiscard]] T *data() { return data_.get(); }
    [[nodiscard]] const T *data() const { return data_.get(); }

    // Math

    // Element-wise Addition
    Tensor operator+(const Tensor &other) const {
      if (shape_ != other.shape_) {
        throw std::invalid_argument("Cannot add tensors of different shapes");
      }
      Tensor result(shape_);
      for (size_t i = 0; i < size_; ++i) {
        result[i] = data_[i] + other.data_[i];
      }
      return result;
    }

    Tensor &operator+=(const Tensor &other) {
      if (shape_ != other.shape_) {
        throw std::invalid_argument("Cannot add tensors of different shapes");
      }
      for (size_t i = 0; i < size_; ++i) {
        data_[i] += other.data_[i];
      }
      return *this;
    }

    // Element-wise Subtraction
    Tensor operator-(const Tensor &other) const {
      if (shape_ != other.shape_) {
        throw std::invalid_argument("Cannot subtract tensors of different shapes");
      }
      Tensor result(shape_);
      for (size_t i = 0; i < size_; ++i) {
        result[i] = data_[i] - other.data_[i];
      }
      return result;
    }

    Tensor &operator-=(const Tensor &other) {
      if (shape_ != other.shape_) {
        throw std::invalid_argument("Cannot subtract tensors of different shapes");
      }
      for (size_t i = 0; i < size_; ++i) {
        data_[i] -= other.data_[i];
      }
      return *this;
    }

    // Element-wise multiplication (Hadamard product)
    Tensor operator*(const Tensor &other) const {
      if (shape_ != other.shape_) {
        throw std::invalid_argument("Cannot multiply tensors of different shapes");
      }

      Tensor result(shape_);
      for (size_t i = 0; i < size_; ++i) {
        result[i] = data_[i] * other.data_[i];
      }
      return result;
    }

    Tensor &operator*=(const Tensor &other) {
      if (shape_ != other.shape_) {
        throw std::invalid_argument("Cannot multiply tensors of different shapes");
      }
      for (size_t i = 0; i < size_; ++i) {
        data_[i] *= other.data_[i];
      }
      return *this;
    }

    // Element-wise division
    Tensor operator/(const Tensor &other) const {
      if (shape_ != other.shape_) {
        throw std::invalid_argument("Cannot divide tensors of different shapes");
      }
      Tensor result(shape_);
      for (size_t i = 0; i < size_; ++i) {
        result[i] = data_[i] / other.data_[i];
      }
      return result;
    }

    Tensor &operator/=(const Tensor &other) {
      if (shape_ != other.shape_) {
        throw std::invalid_argument("Cannot divide tensors of different shapes");
      }
      for (size_t i = 0; i < size_; ++i) {
        data_[i] /= other.data_[i];
      }
      return *this;
    }

    // Scalar Operations
    Tensor operator*(T scalar) const {
      Tensor result(shape_);
      for (size_t i = 0; i < size_; ++i) {
        result[i] = data_[i] * scalar;
      }
      return result;
    }

    friend Tensor operator*(T scalar, const Tensor &tensor) {
      return tensor * scalar;
    }

    // Matrix Multiplication

    [[nodiscard]] bool is_matrix() const { return ndim() == 2; }

    Tensor matmul(const Tensor &other) const {
      if (!(is_matrix() && other.is_matrix())) {
        throw std::invalid_argument("Only matrices can be multiplied");
      }

      size_t m = shape_[0];
      size_t n = shape_[1];
      size_t p = other.shape_[1];

      if (n != other.shape_[0]) {
        throw std::invalid_argument("Dimensions of matrices do not match");
      }

      Tensor result({m, p});
      result.fill(0);

      for (size_t i = 0; i < m; ++i) {
        for (size_t k = 0; k < n; ++k) {
          T val = at({i, k});
          for (size_t j = 0; j < p; ++j) {
            result.at({i, j}) += val * other.at({k, j});
          }
        }
      }

      return result;
    }
  };
}

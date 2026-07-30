/**
 * @file layers.hpp
 * @brief Parameterised layers shared across all models: Dense, Dropout.
 *
 * Dense weight initialisation
 * ───────────────────────────
 *   He/Kaiming (default, pairs with ReLU):
 *     W ~ N(0, sqrt(2 / fan_in))
 *
 *   Xavier/Glorot (for Sigmoid/Tanh):
 *     W ~ U(-sqrt(6 / (fan_in + fan_out)), +sqrt(6 / (fan_in + fan_out)))
 *
 * Optimizer protocol
 * ──────────────────
 *   Dense accepts a const Optimizer<T>& prototype and clones it independently
 *   for the weight matrix W and the bias vector b.  Each clone starts with
 *   zeroed moment tensors, so they maintain independent per-parameter state.
 *
 *   Example:
 *     dl::Adam<float> adam(0.001f);
 *     model.add(std::make_unique<dl::Dense<float>>(784, 256, adam));
 */

#pragma once
#include "layer.hpp"
#include "optimizers.hpp"
#include "tensor.hpp"

#include <cmath>
#include <memory>
#include <random>

namespace dl {

  // ── Dense (Fully-connected) ───────────────────────────────────────────────
  //
  // forward : y = W x + b         W:(out,in)  x:(in,1)  b:(out,1)
  // backward: ∂L/∂x = W^T · g    (in,1)
  //           ΔW    = outer(g, x) (out,in)
  //           Δb    = g           (out,1)

  template<typename T>
    requires std::is_arithmetic_v<T>
  class Dense final : public Layer<T> {
    Tensor<T> weights_;      // (out, in)
    Tensor<T> bias_;         // (out, 1)
    Tensor<T> saved_input_;  // (in,  1)  — set by forward, read by backward

    std::unique_ptr<Optimizer<T>> opt_w_;
    std::unique_ptr<Optimizer<T>> opt_b_;

  public:
    /**
     * @param input_dim   Number of input features (fan_in)
     * @param output_dim  Number of output neurons  (fan_out)
     * @param opt_proto   Optimizer prototype — cloned for W and b separately
     * @param he_init     true → He init (ReLU); false → Xavier init (Sigmoid/Tanh)
     */
    Dense(size_t            input_dim,
          size_t            output_dim,
          const Optimizer<T>& opt_proto,
          bool              he_init = true)
      : weights_({output_dim, input_dim}),
        bias_({output_dim, 1}),
        saved_input_({input_dim, 1}),
        opt_w_(opt_proto.clone()),
        opt_b_(opt_proto.clone())
    {
      bias_.fill(T{0});

      std::mt19937 rng(std::random_device{}());

      if (he_init) {
        // He / Kaiming:  W ~ N(0, sqrt(2/fan_in))
        const T std_dev = std::sqrt(T{2} / static_cast<T>(input_dim));
        std::normal_distribution<T> dist(T{0}, std_dev);
        for (size_t i = 0; i < weights_.size(); ++i)
          weights_.data()[i] = dist(rng);
      } else {
        // Xavier / Glorot:  W ~ U(-limit, +limit)
        const T limit = std::sqrt(T{6} / static_cast<T>(input_dim + output_dim));
        std::uniform_real_distribution<T> dist(-limit, limit);
        for (size_t i = 0; i < weights_.size(); ++i)
          weights_.data()[i] = dist(rng);
      }
    }

    Tensor<T> forward(const Tensor<T>& input) override {
      saved_input_ = input;                         // shallow copy (safe: read-only in bwd)
      return weights_.matmul(input) + bias_;        // (out,1)
    }

    Tensor<T> backward(const Tensor<T>& grad_output) override {
      // Gradient w.r.t. input  → pass to the layer below
      auto grad_input = weights_.transpose().matmul(grad_output);  // (in,1)

      // Gradient w.r.t. weights and bias → update via optimizers
      auto grad_w = Tensor<T>::outer(grad_output, saved_input_);   // (out,in)
      opt_w_->step(weights_, grad_w);
      opt_b_->step(bias_,    grad_output);

      return grad_input;
    }

    /** Direct access to weight / bias storage for custom initialisation. */
    T*       weights_data()       { return weights_.data(); }
    const T* weights_data() const { return weights_.data(); }
    size_t   weights_size()  const{ return weights_.size(); }

    T*       bias_data()       { return bias_.data(); }
    const T* bias_data() const { return bias_.data(); }
    size_t   bias_size()  const{ return bias_.size(); }
  };

  // ── Dropout ───────────────────────────────────────────────────────────────
  //
  // forward (train): mask each element with Bernoulli(1-p), scale by 1/(1-p)
  // forward (eval) : identity
  // backward       : multiply by saved mask (or identity in eval)

  template<typename T>
    requires std::is_arithmetic_v<T>
  class Dropout final : public Layer<T> {
    T         drop_prob_;           // probability of zeroing an element
    Tensor<T> mask_{{1}};
    bool      training_ = true;
    std::mt19937 rng_;

  public:
    /**
     * @param drop_prob  Probability of dropping a unit (0 = keep all, 0.5 = drop half)
     * @param seed       RNG seed (default: hardware random)
     */
    explicit Dropout(T drop_prob, unsigned seed = std::random_device{}())
      : drop_prob_(drop_prob), rng_(seed) {}

    void set_training(bool training) override { training_ = training; }

    Tensor<T> forward(const Tensor<T>& input) override {
      if (!training_) return input;

      mask_ = Tensor<T>(input.shape());
      const T scale = T{1} / (T{1} - drop_prob_);
      std::bernoulli_distribution dist(static_cast<double>(T{1} - drop_prob_));

      for (size_t i = 0; i < mask_.size(); ++i)
        mask_.data()[i] = dist(rng_) ? scale : T{0};

      return input * mask_;
    }

    Tensor<T> backward(const Tensor<T>& grad) override {
      if (!training_) return grad;
      return grad * mask_;
    }
  };

} // namespace dl

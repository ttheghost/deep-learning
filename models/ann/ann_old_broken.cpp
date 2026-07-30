#include <dl/dl.h>
#include <helper/mnist.hpp>

#include <iostream>
#include <list>
#include <chrono>
#include <random>

template<typename T>
  requires std::is_arithmetic_v<T>
class Sequential {
  std::list<std::unique_ptr<dl::Layer<T> > > layers_;

public:
  void add(std::unique_ptr<dl::Layer<T> > layer) {
    layers_.push_back(std::move(layer));
  }

  dl::Tensor<T> forward(const dl::Tensor<T> &input) {
    dl::Tensor<T> x = input;
    for (auto &l: layers_) x = l->forward(x);
    return x;
  }

  dl::Tensor<T> backward(const dl::Tensor<T> &grad) {
    dl::Tensor<T> g = grad;
    for (auto it = layers_.rbegin(); it != layers_.rend(); ++it) g = (*it)->backward(g);
    return g;
  }
};

template<typename T>
  requires std::is_arithmetic_v<T>
class Dense : public dl::Layer<T> {
  dl::Tensor<T> weights_;
  dl::Tensor<T> bias_;
  T learning_rate_;
  dl::Tensor<T> saved_input_;

public:
  Dense(const size_t input_dim, const size_t output_dim, const T learning_rate)
    : weights_({output_dim, input_dim}),
      bias_({output_dim, 1}), learning_rate_(learning_rate), saved_input_({1}) {
    static int layer_counter = 0;
    T limit = std::sqrt(static_cast<T>(6.0) / static_cast<T>(input_dim + output_dim));

    std::mt19937 gen(1337 + (layer_counter++) * 1000);
    std::uniform_real_distribution<T> dist(-limit, limit);

    for (size_t i = 0; i < weights_.size(); ++i) {
      weights_.data()[i] = dist(gen);
    }

    bias_.fill(0);
  }

  dl::Tensor<T> forward(const dl::Tensor<T> &input) override {
    saved_input_ = input;
    return weights_.matmul(input) + bias_;
  }

  dl::Tensor<T> backward(const dl::Tensor<T> &grad_output) override {
    auto grad_input = weights_.transpose().matmul(grad_output);

    weights_ -= learning_rate_ * dl::Tensor<T>::outer(grad_output, saved_input_);
    bias_ -= learning_rate_ * grad_output;

    if (weights_.shape()[0] == 10) {   // last dense has 10 output neurons
      std::cout << "Last dense weights row0[0:3]: "
                << weights_.at({0,0}) << " " << weights_.at({0,1}) << " " << weights_.at({0,2}) << "\n";
      std::cout << "Last dense weights row1[0:3]: "
                << weights_.at({1,0}) << " " << weights_.at({1,1}) << " " << weights_.at({1,2}) << "\n";
    }

    return grad_input;
  }
};

template<typename T>
  requires std::is_arithmetic_v<T>
class ActivationSigmoid : public dl::Layer<T> {
  dl::Tensor<T> saved_output_ = {0};

public:
  dl::Tensor<T> forward(const dl::Tensor<T> &input) override {
    saved_output_ = 1 / (1 + (-input).exp());
    return saved_output_;
  }

  dl::Tensor<T> backward(const dl::Tensor<T> &grad_output) override {
    return grad_output * saved_output_ * (1 - saved_output_);
  }
};

template<typename T>
  requires std::is_arithmetic_v<T>
class ActivationSoftmax : public dl::Layer<T> {
  dl::Tensor<T> saved_output_ = {0};

public:
  dl::Tensor<T> forward(const dl::Tensor<T> &input) override {
    dl::Tensor<T> shifted = input - input.max();
    dl::Tensor<T> exps = shifted.exp();
    saved_output_ = exps / exps.sum();
    return saved_output_;
  }

  dl::Tensor<T> backward(const dl::Tensor<T> &grad_output) override {
    return grad_output;
    auto dot = grad_output.dot(saved_output_);
    return saved_output_ * (grad_output - dot);
  }
};

int main() {
  try {
    std::cout << "Loading MNIST dataset..." << std::endl;
    auto train_images = load_mnist_images("datasets/mnist/train-images.idx3-ubyte");
    auto train_labels = load_mnist_labels("datasets/mnist/train-labels.idx1-ubyte");
    std::cout << "Successfully loaded " << train_images.size() << " samples.\n";

    for (auto &img : train_images) {
      img = img / 255.0f;
    }

    Sequential<float> model;
    model.add(std::make_unique<Dense<float> >(784, 128, 0.1f));
    model.add(std::make_unique<ActivationSigmoid<float> >());
    model.add(std::make_unique<Dense<float> >(128, 64, 0.1f));
    model.add(std::make_unique<ActivationSigmoid<float> >());
    model.add(std::make_unique<Dense<float> >(64, 10, 0.1f));
    model.add(std::make_unique<ActivationSoftmax<float> >());

    const size_t epochs = 5;
    const size_t num_samples = 10000;
    const size_t print_interval = 500;

    std::cout << "\nStarting Training Loop...\n";

    for (size_t epoch = 0; epoch < epochs; ++epoch) {
      float total_loss = 0.0f;
      size_t correct_predictions = 0;

      auto start_time = std::chrono::high_resolution_clock::now();

      for (size_t i = 0; i < num_samples; ++i) {
        const auto &x = train_images[i]; // Shape (784, 1)
        const auto &y = train_labels[i]; // Shape (10, 1)

        // 1. Forward Pass
        dl::Tensor<float> pred = model.forward(x);

        // 2. Compute Loss Gradient (Cross Entropy + Softmax derivative simplifies to: pred - target)
        dl::Tensor<float> grad_loss = pred - y;

        // 3. Backward Pass (updates weights dynamically)
        model.backward(grad_loss);

        // Track Loss (-sum(y * log(pred)))
        for (size_t k = 0; k < 10; ++k) {
          if (y.data()[k] == 1.0f) {
            total_loss -= std::log(std::max(pred.data()[k], 1e-7f));
          }
        }

        // Track Accuracy
        const size_t predicted_class = pred.argmax();
        const size_t actual_class = y.argmax();
        if (predicted_class == actual_class) {
          correct_predictions++;
        }

        if ((i + 1) % print_interval == 0 || i == num_samples - 1) {
          auto now = std::chrono::high_resolution_clock::now();
          double elapsed_sec = std::chrono::duration<double>(now - start_time).count();
          double samples_per_sec = (i + 1) / elapsed_sec;
          float current_acc = (static_cast<float>(correct_predictions) / (i + 1)) * 100.0f;
          float current_avg_loss = total_loss / (i + 1);

          std::cout << "\rEpoch " << (epoch + 1) << "/" << epochs
                    << " [" << std::setw(5) << (i + 1) << "/" << num_samples << "]"
                    << " (" << std::fixed << std::setprecision(1) << (static_cast<float>(i + 1) / num_samples * 100.0f) << "%)"
                    << " | Loss: " << std::setprecision(4) << current_avg_loss
                    << " | Acc: " << std::setprecision(1) << current_acc << "%"
                    << " | Speed: " << std::setprecision(1) << samples_per_sec << " samples/s"
                    << std::flush;
        }
      }

      float avg_loss = total_loss / num_samples;
      float accuracy = (static_cast<float>(correct_predictions) / num_samples) * 100.0f;

      std::cout << "Epoch " << epoch + 1 << "/" << epochs
          << " - Loss: " << avg_loss
          << " - Accuracy: " << accuracy << "%\n";
    }
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }

  return 0;
}

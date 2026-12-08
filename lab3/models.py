import torch


class RBM:
    def __init__(self, visible_size, hidden_size, cd_k=1):
        self.W = 0.1 * torch.randn(visible_size, hidden_size)
        self.v_bias = torch.zeros(visible_size)
        self.h_bias = torch.zeros(hidden_size)
        self.cd_k = cd_k

    def hidden_prob(self, visible):
        return torch.sigmoid(visible @ self.W + self.h_bias)

    def visible_prob(self, hidden):
        return torch.sigmoid(hidden @ self.W.T + self.v_bias)

    def gibbs(self, hidden, steps):
        if steps < 1:
            raise ValueError("Potreban je barem jedan Gibbsov korak.")
        for _ in range(steps):
            visible_prob = self.visible_prob(hidden)
            visible = visible_prob.bernoulli()
            hidden_prob = self.hidden_prob(visible)
            hidden = hidden_prob.bernoulli()
        return visible_prob, visible, hidden_prob

    def update(self, visible, learning_rate):
        positive = self.hidden_prob(visible)
        _, negative_visible, negative = self.gibbs(positive.bernoulli(), self.cd_k)
        self.W += (learning_rate / len(visible)) * (
            visible.T @ positive - negative_visible.T @ negative
        )
        self.v_bias += learning_rate * (visible - negative_visible).mean(dim=0)
        self.h_bias += learning_rate * (positive - negative).mean(dim=0)

    def reconstruct(self, visible):
        return self.visible_prob(self.hidden_prob(visible).bernoulli())

    def generate(self, hidden, steps):
        probabilities, _, _ = self.gibbs(hidden, steps)
        return probabilities


class DBN:
    def __init__(self, bottom, top):
        self.bottom = bottom
        self.top = top

    def encode(self, visible):
        return self.bottom.hidden_prob(visible).bernoulli()

    def decode(self, hidden):
        return self.bottom.visible_prob(hidden)

    def reconstruct(self, visible, steps=2):
        top_hidden = self.top.hidden_prob(self.encode(visible)).bernoulli()
        return self.generate(top_hidden, steps)

    def generate(self, top_hidden, steps):
        _, hidden, _ = self.top.gibbs(top_hidden, steps)
        return self.decode(hidden)


class FineTunedDBN(DBN):
    def __init__(self, base, cd_k=2):
        super().__init__(base.bottom, RBM(*base.top.W.shape, cd_k=cd_k))
        self.top.W.copy_(base.top.W)
        self.top.v_bias.copy_(base.top.v_bias)
        self.top.h_bias.copy_(base.top.h_bias)
        self.R = base.bottom.W.clone()
        self.W_down = base.bottom.W.T.contiguous().clone()
        self.up_bias = base.bottom.h_bias.clone()
        self.down_bias = base.bottom.v_bias.clone()

    def encode(self, visible):
        return torch.sigmoid(visible @ self.R + self.up_bias).bernoulli()

    def decode(self, hidden):
        return torch.sigmoid(hidden @ self.W_down + self.down_bias)

    def update(self, visible, learning_rate):
        hidden_up = self.encode(visible)
        wake_error = visible - self.decode(hidden_up).bernoulli()

        # Negativna faza gornjeg RBM-a daje skriveno stanje za fazu spavanja.
        positive = self.top.hidden_prob(hidden_up)
        _, hidden_down, negative = self.top.gibbs(positive.bernoulli(), self.top.cd_k)
        dream = self.decode(hidden_down).bernoulli()
        sleep_error = hidden_down - self.encode(dream)

        scale = learning_rate / len(visible)
        self.W_down.addmm_(hidden_up.T, wake_error, alpha=scale)
        self.down_bias += learning_rate * wake_error.mean(dim=0)
        self.R.addmm_(dream.T, sleep_error, alpha=scale)
        self.up_bias += learning_rate * sleep_error.mean(dim=0)
        self.top.W.addmm_(hidden_up.T, positive, alpha=scale)
        self.top.W.addmm_(hidden_down.T, negative, alpha=-scale)
        self.top.v_bias += learning_rate * (hidden_up - hidden_down).mean(dim=0)
        self.top.h_bias += learning_rate * (positive - negative).mean(dim=0)

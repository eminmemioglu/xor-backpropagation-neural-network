
#####################
#Bearbeitet von Muhammed Emin Memioğlu und Harun Baklan
#####################

import numpy as np

from is_nn_backprop import XORNetBase

def sigmoid(x):
    return 1/(1+np.exp(-x))

def sigmoid_derivative(fx):
    return fx * (1 - fx)

class XORNet(XORNetBase):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        _, fx_hidden, y = self.forward_implementation(x)
        self.x = x
        self.fx_hidden = fx_hidden
        self.y = float(y[0])
        return 1 if self.y>0.5 else 0

    def backprop(self, eta, epochs):
        '''This is the implementation for the Backpropagation Algorithm where the
        two functions forward_implementation and backprop_implementation are called.
        Input: Lernrate, Anzahl an Lernepochen
        Output: Average Losses pro Epoche
        '''
        losses = np.empty(epochs)
        for epoch in range(epochs):
            loss = 0
            delta_w_out_sum = np.zeros_like(self.weights[1])
            delta_w_hidden_sum = np.zeros_like(self.weights[0])

            for i, sample in enumerate(self.data):
                x, o = sample
                x, fx_hidden, y = self.forward_implementation(x)

                error, delta_w_hidden, delta_w_out = self.backprop_implementation(eta, x, o, y, fx_hidden)

                delta_w_out_sum += delta_w_out
                delta_w_hidden_sum += delta_w_hidden

                loss += np.mean(error ** 2)

            #update
            self.weights[0] += delta_w_hidden_sum
            self.weights[1] += delta_w_out_sum

            # Durchschnittlichen Fehler
            average_loss = loss / len(self.data)
            losses[epoch] = average_loss

        return losses

    def forward_implementation(self, x):
        x_ext = np.append(x, -1)  # Eingabe um Bias erweitern

        """
        Execute forward step

        position arguments:
            x -- Netz Input
        
        return 
            x_ext -- input extended by bias
            fx_hidden -- output of hidden layer
            y -- output of output layer
        
        TODO @students: implementation for fx_hidden and y
        """
        #Multiplikation der Eingabewerte mit der ersten Schicht
        net_hidden = np.dot(self.weights[0], x_ext)

        #sigmoid function
        fx_hidden_raw = sigmoid(net_hidden)

        #bias hinzufügen
        fx_hidden = np.append(fx_hidden_raw, -1)

        #Berechnung für Schicht 2
        net_y = np.dot(self.weights[1], fx_hidden)

        y = sigmoid(net_y)

        return x_ext, fx_hidden, y

    def backprop_implementation(self, eta, x, o, y, fx_hidden):
        # Fehlerberechnung

        """
        Execute backpropagation step

        position arguments:
            eta -- Lernrate
            x -- Netzinput
            o -- expected output
            y -- actual output
            fx_hidden -- output of hidden layer

        return
            error -- error
            delta_w_hidden -- weight change of hidden layer
            delta_w_out -- weight change of output layer

        TODO @students: implementation for error, delta_w_out and delta_w_hidden
        """

        error = o - y

        # error *gradiant verfahren
        delta_out = error * sigmoid_derivative(y)

        delta_w_out = eta * np.outer(delta_out, fx_hidden)

        #eliminiere bias für ableiten
        weights_layer2_no_bias = self.weights[1][:, :-1]
        fx_hidden_raw = fx_hidden[:-1]

        error_hidden = np.dot(delta_out, weights_layer2_no_bias)

        delta_hidden = error_hidden * sigmoid_derivative(fx_hidden_raw)
        delta_w_hidden = eta * np.outer(delta_hidden, x)


        return error, delta_w_hidden, delta_w_out

package dev.bozlak.ann.activation_functions;

import dev.bozlak.ann.ActivationFunction;

public interface LeakyReLU extends ActivationFunction {    

    float getLeakyEpsilon();
    void updateLeakyEpsilon(float newEpsilon);
}

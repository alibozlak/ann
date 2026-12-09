package dev.bozlak.ann.activation_functions;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

public class LeakyReLUImpl implements LeakyReLU {

    private float epsilon;

    public LeakyReLUImpl(float smallEpsilonPositiveNumber){
        this.validateEpsilon(smallEpsilonPositiveNumber);
        this.epsilon = smallEpsilonPositiveNumber;
    }

    private void validateEpsilon(float epsilon){
        if (epsilon <= 0)
            throw new RuntimeException("Epsilon should be greater than 0 !!");
        if (epsilon >= 1)
            throw new RuntimeException("Epsilon should be less than 1 !!"); 
    }

    @Override
    public INDArray dg_dz(INDArray zColumnMatrix) {
        INDArray reluMatrix = zColumnMatrix.gte(0.0f).castTo(zColumnMatrix.dataType());
        reluMatrix.muli(1.0f - this.epsilon).addi(this.epsilon);

        return reluMatrix;
    }

    @Override
    public String getName() {
        return "Leaky ReLU";
    }

    @Override
    public INDArray apply(INDArray zMatrix) {
        INDArray leakyMatrix = zMatrix.mul(this.epsilon);
        Transforms.max(leakyMatrix, zMatrix, false);

        return leakyMatrix;
    }

    @Override
    public float getLeakyEpsilon() {
        return this.epsilon;
    }

    @Override
    public void updateLeakyEpsilon(float newEpsilon) {
        this.validateEpsilon(newEpsilon);
        this.epsilon = newEpsilon;
    }

    @Override
    public ActivationFunction getEnumActivationFunction() {
        return ActivationFunction.LEAKY_RELU;
    }
}

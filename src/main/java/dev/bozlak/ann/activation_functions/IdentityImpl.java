package dev.bozlak.ann.activation_functions;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

public class IdentityImpl implements IdentityFunction {

    public static final IdentityFunction INSTANCE = new IdentityImpl();

    private IdentityImpl(){}

    @Override
    public String getName() {
        return "Identity";
    }

    @Override
    public ActivationFunction getEnumActivationFunction() {
        return ActivationFunction.IDENTITY;
    }

    @Override
    public INDArray dg_dz(INDArray zColumnMatrix) {
        return Nd4j.onesLike(zColumnMatrix);
    }

    @Override
    public INDArray apply(INDArray zMatrix) {
        return zMatrix;
    }
}

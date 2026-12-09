package dev.bozlak.ann.activation_functions;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

public class ReLUFunctionImpl implements ReLUFunction {

    private static final ReLUFunction INSTANCE = new ReLUFunctionImpl();

    private ReLUFunctionImpl(){}

    public static ReLUFunction getInstance(){
        return INSTANCE;
    }

    @Override
    public INDArray dg_dz(INDArray zColumnMatrix) {
        return zColumnMatrix.gte(0.0f).castTo(zColumnMatrix.dataType());
    }

    @Override
    public String getName() {
        return "ReLU";
    }

    @Override
    public INDArray apply(INDArray zMatrix) {
        return Transforms.max(zMatrix, 0.0, true);
    }

    @Override
    public ActivationFunction getEnumActivationFunction() {
        return ActivationFunction.RELU;
    }
    
}

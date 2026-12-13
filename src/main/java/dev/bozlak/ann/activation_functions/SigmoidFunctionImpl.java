package dev.bozlak.ann.activation_functions;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

public class SigmoidFunctionImpl implements SigmoidFunction {

    private static SigmoidFunction INSTANCE;

    private SigmoidFunctionImpl(){}

    public static SigmoidFunction getInstance(){
        if (INSTANCE == null)
            INSTANCE = new SigmoidFunctionImpl();
        return INSTANCE;
    }

    @Override
    public INDArray apply(INDArray zTensor) {
        INDArray minusZTensor = zTensor.mul(-1);
        Transforms.exp(minusZTensor, false);
        minusZTensor.addi(1).rdivi(1);

        return minusZTensor;
    }

    @Override
    public INDArray dg_dz(INDArray zTensor) {
        INDArray sigmoidOutputTensor = this.apply(zTensor);
        return this.dLayerOutput_dz(sigmoidOutputTensor);
    }

    @Override
    public String getName() {
        return "Sigmoid";
    }

    public INDArray dLayerOutput_dz(INDArray layerOutputTensor) {
        INDArray oneMinusOutputTensor = layerOutputTensor.mul(-1).addi(1);
        oneMinusOutputTensor.muli(layerOutputTensor);
        
        return oneMinusOutputTensor;
    }

    @Override
    public ActivationFunction getEnumActivationFunction() {
        return ActivationFunction.SIGMOID;
    }

    @Override
    public INDArray applyWith2DTensor(INDArray zMatrix) {
        INDArray minusZMatrix2dTensor = zMatrix.mul(-1);
        Transforms.exp(minusZMatrix2dTensor, false);
        minusZMatrix2dTensor.addi(1).rdivi(1);

        return minusZMatrix2dTensor;
    }
}

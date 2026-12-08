package dev.bozlak.ann;

import org.nd4j.linalg.api.ndarray.INDArray;

public class LayerImpl implements Layer {

    private INDArray weightMatrix;
    private INDArray biasMatrix;
    private ActivationFunction activationFunction;

    public LayerImpl(INDArray initialWeightMatrix, INDArray initialBiasMatrix, ActivationFunction activationFunction) {
        this.validateWeightMatrixAndBiasMatrixRowCountEqual(weightMatrix, biasMatrix);
        this.weightMatrix = initialWeightMatrix;
        this.biasMatrix = initialBiasMatrix;
        this.activationFunction = activationFunction;
    }

    @Override
    public INDArray getWeightMatrix() {
        return this.weightMatrix;
    }

    @Override
    public INDArray getBiasMatrix() {
        return this.biasMatrix;
    }

    @Override
    public void updateWeightMatrix(INDArray newWeightMatrix) {
        if (this.weightMatrix.rows() != newWeightMatrix.rows())
            throw new RuntimeException("New and previous weight matrix row size mismatch !!");
        if (this.weightMatrix.columns() != newWeightMatrix.columns())
            throw new RuntimeException("New and previous weight matrix column size mismatch !!");
        
        this.weightMatrix = newWeightMatrix;
    }
    
    @Override
    public void updateBiasMatrix(INDArray newBiasMatrix) {
        if (this.biasMatrix.rows() != newBiasMatrix.rows())
            throw new RuntimeException("New and previous bias matrix row size mismatch !!");
        if (newBiasMatrix.columns() != 1)
            throw new RuntimeException("New bias matrix column size should be 1 !!");

        this.biasMatrix = newBiasMatrix;

    }

    @Override
    public INDArray apply(INDArray layerInputMatrix) {
        INDArray zMatrix = AffinTransformer.apply(layerInputMatrix, this); 
        return this.activationFunction.apply(zMatrix);  
    }

    @Override
    public ActivationFunction getActivationFunction() {
        return this.activationFunction;
    }

    @Override
    public void updateActivationFunction(ActivationFunction newActivationFunction) {
        this.activationFunction = newActivationFunction;
    }

    @Override
    public INDArray dLayerOutputColumnMatrix_dLayerInputColumnMatrix(INDArray layerInputColumnMatrix) {
        INDArray zColumnMatrix = AffinTransformer.apply(layerInputColumnMatrix, this);

        zColumnMatrix = this.activationFunction.vectorized_dg_dz_inplace(zColumnMatrix);
        return zColumnMatrix.mul(this.weightMatrix);    // <--- Broadcasting and Elementwise multiplication.
    }

    private void validateWeightMatrixAndBiasMatrixRowCountEqual(INDArray weightMatrix, INDArray biasMatrix){
        if (weightMatrix.rows() != biasMatrix.rows())
            throw new RuntimeException("Parameter matrices row counts mismath !!");
    }

    public static final class AffinTransformer  {
        
        public static INDArray apply(INDArray layerInputMatrix, Layer layer) {
            return layer.getWeightMatrix().mmul(layerInputMatrix).addi( layer.getBiasMatrix() );
        }
    } 
}

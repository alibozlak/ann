package dev.bozlak.ann;

import org.nd4j.linalg.api.ndarray.INDArray;

public class LayerImpl implements Layer {

    private INDArray weightMatrix;
    private INDArray biasMatrix;
    private ActivationFunction activationFunction;

    public LayerImpl(INDArray initialWeightMatrix, INDArray initialBiasMatrix, ActivationFunction activationFunction) {
        this.validateWeightMatrixAndBiasMatrixRowCountEqual(initialWeightMatrix, initialBiasMatrix);
        this.validateBiasMatrixHasOneColumn(initialBiasMatrix);
        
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
        this.validateBiasMatrixHasOneColumn(newBiasMatrix);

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
    public INDArray dLayerOutput_dz_columnMatrix(INDArray layerInputColumnMatrix) {
        INDArray zColumnMatrix = AffinTransformer.apply(layerInputColumnMatrix, this);
        return this.activationFunction.dg_dz(zColumnMatrix);
    }

    @Override
    public INDArray dLayerOutputColumnMatrix_dLayerInputColumnMatrix(INDArray layerInputColumnMatrix) {
        INDArray dLayerOutputMatrixDzColumnMatrix = this.dLayerOutput_dz_columnMatrix(layerInputColumnMatrix);
        return dLayerOutputMatrixDzColumnMatrix.mul(this.weightMatrix);    // <--- Broadcasting and Elementwise multiplication.
    }

    @Override
    public INDArray dLayerOutputColumnMatrix_dW_matrix(INDArray layerInputColumnMatrix) {
        INDArray dLayerOutputMatrixDzColumnMatrix = this.dLayerOutput_dz_columnMatrix(layerInputColumnMatrix);
        return dLayerOutputMatrixDzColumnMatrix.mul( layerInputColumnMatrix.transpose() );
    }

    @Override
    public INDArray dLayerOutputColumnMatrix_dB_matrix(INDArray layerInputColumnMatrix) {
        return this.dLayerOutput_dz_columnMatrix(layerInputColumnMatrix);
    }

    private void validateWeightMatrixAndBiasMatrixRowCountEqual(INDArray weightMatrix, INDArray biasMatrix){
        if (weightMatrix.rows() != biasMatrix.rows())
            throw new RuntimeException("Parameter matrices row counts mismath !!");
    }

    private void validateBiasMatrixHasOneColumn(INDArray biasMatrix) {
        if (biasMatrix.columns() != 1)
            throw new RuntimeException("New bias matrix column size should be 1 !!");
    }

    public static final class AffinTransformer  {
        
        public static INDArray apply(INDArray layerInputMatrix, Layer layer) {
            return layer.getWeightMatrix().mmul(layerInputMatrix).addi( layer.getBiasMatrix() );
        }
    }
}

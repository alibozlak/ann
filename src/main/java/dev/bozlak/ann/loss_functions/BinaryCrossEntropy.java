package dev.bozlak.ann.loss_functions;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

import dev.bozlak.ann.ANN;
import dev.bozlak.ann.LossFunction;

public class BinaryCrossEntropy implements LossFunction, DL_Dz_Derivativable {

    private static final double EPSILON = 1e-7;
    private static final float MIN_DENOMINATOR = 1e-30f;

    private static final BinaryCrossEntropy INSTANCE = new BinaryCrossEntropy();

    private BinaryCrossEntropy(){}

    public static BinaryCrossEntropy getInstance(){
        return INSTANCE;
    }

    @Override
    public float dLoss_dNNPrediction(float nnPrediciton, float realLabel) {
        float down = (1 - nnPrediciton) * nnPrediciton; 
        return (nnPrediciton - realLabel) / down;
    }

    @Override
    public INDArray calculteLoss(
        ANN neuralNetwork, 
        INDArray datasetOrSingleSample, 
        INDArray labelsetOtSingleLable
    ) {
        // Logistic Regression NaN problem. (yHat SHOULD NOT BE 0 OR 1 !!. Because log(0) or ln(0) undefined..) : 
            // INDArray nnPredicitonMatrix = neuralNetwork.apply(datasetOrSingleSample);
            INDArray nnPredicitonMatrix = Transforms.max(
                neuralNetwork.apply(datasetOrSingleSample), EPSILON, true
            );
            Transforms.min(nnPredicitonMatrix, 1.0-EPSILON, false);
        // ******************************************************************************************************

        INDArray oneMinusPredictionMatrix = nnPredicitonMatrix.mul(-1).addi(1);
        Transforms.log(nnPredicitonMatrix, false);          // <----- ln(0) problem.. yHat should not 0 !! 
        Transforms.log(oneMinusPredictionMatrix, false);    // <----- ln(0) problem.. yHat should not 1 !!

        nnPredicitonMatrix.muli(labelsetOtSingleLable);
        INDArray oneMinusLabelMatrix = labelsetOtSingleLable.mul(-1).addi(1);     
        oneMinusPredictionMatrix.muli(oneMinusLabelMatrix);
        
        nnPredicitonMatrix.addi(oneMinusPredictionMatrix);
        return nnPredicitonMatrix.muli(-1);
    }

    @Override
    public INDArray dLoss_dz(INDArray nnPredictionMatrix, INDArray labelMatrix) {
        return labelMatrix.mul(-1).addi(nnPredictionMatrix);
    }

    @Override
    public INDArray dLoss_dyHat_matrix(INDArray nnPredictionMatrix, INDArray labelMatrix) {
        INDArray oneMinusYHatMatrix = nnPredictionMatrix.mul(-1).addi(1);
        oneMinusYHatMatrix.muli(nnPredictionMatrix);
        // oneMinusYHat SHOULD NOT BE 0 !!. Because "Divided by 0" problem..
            Transforms.max(oneMinusYHatMatrix, MIN_DENOMINATOR, false);
        // *****************************************************************

        INDArray yHatMinusYMatrix = labelMatrix.mul(-1).addi(nnPredictionMatrix);
        return yHatMinusYMatrix.divi(oneMinusYHatMatrix);   // <---- Divided by 0 problem. (1-yHat)*yHat should not 0 !!
    }
}

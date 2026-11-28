package com.grievance.ai.model;

import jakarta.persistence.*;
import lombok.*;
import java.math.BigDecimal;
import java.time.LocalDateTime;

@Entity
@Table(name = "complaint_predictions")
@Getter
@Setter
@NoArgsConstructor
@AllArgsConstructor
@Builder
public class ComplaintPrediction {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @ManyToOne(fetch = FetchType.LAZY)
    @JoinColumn(name = "complaint_id", nullable = false)
    private Complaint complaint;

    @Column(name = "predicted_category", nullable = false, length = 100)
    private String predictedCategory;

    @Column(name = "category_confidence", nullable = false, precision = 5, scale = 4)
    private BigDecimal categoryConfidence;

    @Column(name = "predicted_urgency", nullable = false, length = 50)
    private String predictedUrgency;

    @Column(name = "nli_scores", nullable = false, columnDefinition = "JSON")
    private String nliScores;

    @Column(name = "priority_score", nullable = false, precision = 4, scale = 3)
    private BigDecimal priorityScore;

    @Column(name = "model_version", nullable = false, length = 50)
    private String modelVersion;

    @Column(name = "created_at", updatable = false)
    private LocalDateTime createdAt = LocalDateTime.now();
}


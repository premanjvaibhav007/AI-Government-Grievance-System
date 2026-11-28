package com.grievance.ai.dto;

import lombok.*;
import java.math.BigDecimal;
import java.time.LocalDateTime;

@Getter
@Setter
@NoArgsConstructor
@AllArgsConstructor
@Builder
public class ComplaintResponseDto {
    private Long id;
    private Long userId;
    private String citizenName;
    private String complaintText;
    private String location;
    private String category;
    private String urgency;
    private String priority;
    private BigDecimal confidence;
    private String status;
    private String departmentName;
    private LocalDateTime createdAt;
    private LocalDateTime updatedAt;

    // AI Prediction Details
    private BigDecimal priorityScore;
    private String nliScores;
    private String handlingGuidance;
    private Integer targetSlaHours;
    private Boolean needsHumanReview;
}


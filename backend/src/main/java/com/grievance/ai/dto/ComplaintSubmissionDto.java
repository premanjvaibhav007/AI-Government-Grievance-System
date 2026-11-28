package com.grievance.ai.dto;

import jakarta.validation.constraints.NotBlank;
import lombok.*;

@Getter
@Setter
@NoArgsConstructor
@AllArgsConstructor
public class ComplaintSubmissionDto {
    @NotBlank
    private String complaintText;

    private String location;
    private String language = "en";
}

